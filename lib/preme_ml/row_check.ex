defmodule PremeMl.RowCheck do
  @moduledoc """
  Independently reconstruct local teacher labels from engine attempts and the
  raw scorer inputs and answers. A receipt covers one complete replay directory.
  Files are trusted local artifacts, as for RecordingGate.
  """
  alias Preme.Playtest.{Attempt, Session}
  alias PremeMl.RecordingGate

  @kinds %{
    priority: :priority,
    targets: :choose_targets,
    mulligan: :mulligan_decision,
    attackers: :declare_attackers,
    blockers: :declare_blockers,
    confirm_may: :confirm_may,
    kicker: :choose_kicker,
    choose_kicker: :choose_kicker,
    choose_buyback: :choose_buyback,
    pay_optional_cost: :pay_optional_cost,
    mulligan_bottom: :mulligan_bottom
  }
  @receipt "row-check.json"

  def paths(dir), do: Path.wildcard(Path.join([dir, "replays", "*.json.gz"])) |> Enum.sort()

  @rows "checked-rows.etf"
  @root Path.expand("../..", __DIR__)

  def check_batch!(dir, suite), do: write_batch!(dir, suite, :verified)
  @doc false
  def check_fixture_batch!(dir, suite), do: write_batch!(dir, suite, :fixture)

  defp checkout do
    {rev, 0} = System.cmd("git", ["rev-parse", "HEAD"], cd: @root)
    {status, 0} = System.cmd("git", ["status", "--porcelain"], cd: @root)
    {String.trim(rev), status == ""}
  end

  defp write_batch!(dir, {_, setup} = suite, mode) do
    receipt = Path.join(dir, @receipt)
    file = Path.join(dir, @rows)

    for path <- [receipt, file] do
      case File.rm(path) do
        :ok -> :ok
        {:error, :enoent} -> :ok
        {:error, reason} -> raise File.Error, reason: reason, path: path, action: "invalidate"
      end
    end

    {commit, clean} = checkout()
    store = Keyword.fetch!(setup, :card_store)
    digest = Preme.CardStore.snapshot_digest(store)

    batches =
      for path <- paths(dir) do
        id = Path.basename(path, ".json.gz")
        [bp] = Path.wildcard(Path.join([dir, "ledger", "repro", id, "findings", "*.etf"]))
        {:ok, raw} = PremeAgents.Replay.load(path)

        for {_, seat} <- raw.seats,
            seat.backend not in [:local, :heuristic, "local", "heuristic"] do
          raise ArgumentError, "hosted teachers unsupported, local teachers only"
        end

        :ok = RecordingGate.certify(path, bp, store)
        {:ok, replay, source} = RecordingGate.load_source(path, digest)
        result = PremeMl.NativeNN.TeacherBridge.build_for_check([path], suite, log?: false)

        unless result.status_counts == %{complete: 1} and result.sources == [source],
          do: raise("bridge refused #{id}: #{inspect(result.status_counts)}")

        bundle = bp |> File.read!() |> :erlang.binary_to_term()
        rows = result.train_rows ++ result.val_rows
        check!(bundle, replay, store, rows)

        game = %{
          file: Path.basename(path),
          sha256: source.replay_sha256,
          rows: length(rows),
          kinds: Enum.frequencies_by(rows, & &1.request.kind),
          verification: verification(path)
        }

        {game, result.train_rows, result.val_rows}
      end

    games = Enum.map(batches, &elem(&1, 0))
    if Enum.sum_by(games, & &1.rows) == 0, do: raise("no checked teacher rows")

    bytes =
      :erlang.term_to_binary(
        %{
          train_rows: Enum.flat_map(batches, &elem(&1, 1)),
          val_rows: Enum.flat_map(batches, &elem(&1, 2))
        },
        [:compressed]
      )

    stamp = %{
      version: 2,
      mode: mode,
      games: games,
      commit: commit,
      clean: clean and checkout() == {commit, true},
      store_digest: digest,
      rows_sha256: RecordingGate.fingerprint(bytes)
    }

    File.write!(file, bytes)
    File.write!(receipt, Jason.encode!(stamp))
    games
  end

  defp verification(path), do: RecordingGate.fingerprint(File.read!(path <> ".verification.json"))

  def load!(dir, store), do: read_batch!(dir, store, "verified")
  @doc false
  def load_fixture!(dir, store), do: read_batch!(dir, store, "fixture")

  defp read_batch!(dir, store, mode) do
    digest = Preme.CardStore.snapshot_digest(store)

    with {:ok, json} <- File.read(Path.join(dir, @receipt)),
         {:ok,
          %{
            "mode" => ^mode,
            "version" => 2,
            "games" => [_ | _] = games,
            "store_digest" => ^digest,
            "commit" => rev
          } = stamp} <- Jason.decode(json),
         true <-
           mode == "fixture" or
             (stamp["clean"] == true and is_binary(rev) and byte_size(rev) == 40),
         true <- Enum.map(games, & &1["file"]) == Enum.map(paths(dir), &Path.basename/1),
         {:ok, bytes} <- File.read(Path.join(dir, @rows)),
         true <- RecordingGate.fingerprint(bytes) == stamp["rows_sha256"] do
      for g <- games do
        path = Path.join([dir, "replays", g["file"]])

        with {:ok, _, source} <- RecordingGate.load_source(path, digest),
             true <-
               source.replay_sha256 == g["sha256"] and verification(path) == g["verification"] do
          :ok
        else
          _ -> raise ArgumentError, "stale row check for #{path}"
        end
      end

      :erlang.binary_to_term(bytes)
    else
      _ -> raise ArgumentError, "missing, dirty or stale row check for #{dir}"
    end
  end

  def check!(bundle, replay, store, rows) do
    decks =
      Map.new(bundle.deck_names, fn {p, names} ->
        {p,
         Enum.map(names, fn name ->
           {:ok, c} = Preme.CardStore.fetch_by_name(store, name)
           c
         end)}
      end)

    state =
      case Attempt.new_game(store, decks, bundle.turn_order, bundle.seed) do
        {:awaiting_input, _, _, s, _} -> s
        {:ok, s, _} -> s
      end

    decisions = Map.new(for %{decision: d} <- replay.beats, is_map(d), do: {d.id, d})

    undone =
      for %{outcome: {:cancelled, %{rolled_back_attempts: ids}}} <- bundle.attempts,
          i <- ids,
          into: MapSet.new(),
          do: i

    {:win, winner} = bundle.outcome

    {final, _, unvisited, left} =
      Enum.reduce(bundle.attempts, {state, Session.new(), decisions, rows}, fn a, acc ->
        {st, session, ds, left} = acc
        opts = [card_store: store] ++ Keyword.take(Map.to_list(a), [:manland_exclude_oid])
        {res, rec, session} = Session.run(session, st, a.player_id, a.action, opts)
        unless rec.outcome == a.outcome, do: raise("attempt diverged at #{a.attempt_index}")
        {d, ds} = Map.pop(ds, a.decision_ref)

        left =
          if d && eligible?(d) && !MapSet.member?(undone, a.attempt_index) do
            answer =
              case a.action do
                {:respond, _, x} -> x
                :auto_pay_optional -> true
                x -> x
              end

            expected =
              labels(@kinds[d.kind], hd(d.prompt_requests), answer, st, a.player_id, store)

            Enum.reduce(expected, left, fn label, rest ->
              case rest do
                [row | tail] ->
                  verify_row!(row, label, st, a, winner)
                  tail

                [] ->
                  raise "missing row at decision #{d.id}"
              end
            end)
          else
            left
          end

        next =
          case res do
            {:ok, s, _} -> s
            _ -> st
          end

        {next, session, ds, left}
      end)

    unless final.outcome == bundle.outcome and left == [] and
             not Enum.any?(Map.values(unvisited), &eligible?/1),
           do: raise("unexpected outcome or extra rows")

    :ok
  end

  defp eligible?(d) do
    d.backend == :local and Map.has_key?(@kinds, d.kind) and d.sub_decisions == [] and
      not d.substituted? and is_nil(d[:recovery]) and length(d.prompt_requests) == 1 and
      (d.metric == :yes_no or (d.metric == :probability and map_size(d.choice_probabilities) > 1))
  end

  defp verify_row!(row, {kind, source, assigned, answer, choices}, st, a, winner) do
    rq = row.request

    tolerance =
      if kind in [
           :mulligan_decision,
           :choose_buyback,
           :choose_kicker,
           :confirm_may,
           :pay_optional_cost
         ], do: 5.1e-5, else: 1.0e-6

    valid =
      rq.kind == kind and rq.state.viewer == a.player_id and rq.state.turn == st.turn_number and
        rq.state.step == st.step and
        row.value_target == if(winner == a.player_id, do: 1.0, else: 0.0) and
        row.answer == answer and row.selected >= 0 and
        Enum.fetch!(rq.actions, row.selected) == answer and
        (source == :any or (rq.source == source and rq.assigned == assigned)) and
        length(rq.actions) == map_size(choices) and
        Enum.sort(rq.actions) == Enum.sort(Map.keys(choices)) and
        length(row.probabilities) == length(rq.actions) and
        Enum.all?(Enum.zip(rq.actions, row.probabilities), fn {x, p} ->
          abs(p - Map.fetch!(choices, x)) < tolerance
        end)

    unless valid,
      do:
        raise(
          "wrong #{kind} row at #{a.decision_ref}: #{inspect({answer, choices, row.answer, rq.actions, row.probabilities})}"
        )
  end

  defp labels(kind, pr, answer, st, player, store) do
    case Map.values(pr.answers) do
      [%{"noul" => p}] ->
        choices =
          if kind == :mulligan_decision,
            do: %{keep: p, mulligan: 1 - p},
            else: %{true => p, false => 1 - p}

        [{kind, :any, nil, answer, choices}]

      [%{"probabilities" => ps}] ->
        total = Enum.sum(Map.values(ps))

        pairs =
          for {k, x} <- pr.offered_actions,
              do:
                {if(kind == :choose_targets, do: List.wrap(x), else: x),
                 Map.fetch!(ps, k) / total}

        choices = Map.new(pairs)

        if kind == :priority and Map.keys(choices) -- Preme.Engine.legal_actions(st, player) != [],
          do: raise("illegal priority choice")

        unless length(pairs) == map_size(ps) and map_size(choices) == length(pairs),
          do: raise("ambiguous raw actions")

        cond do
          kind in [:declare_attackers, :declare_blockers] ->
            combat(kind, st, answer, pairs, player, store)

          kind == :pay_optional_cost and Enum.any?(Map.keys(choices), &(not is_boolean(&1))) ->
            []

          kind == :choose_targets and Enum.any?(Map.keys(choices), &(length(&1) != 1)) ->
            []

          kind == :mulligan_bottom ->
            [{kind, :any, nil, hd(answer), choices}]

          true ->
            [{kind, :any, nil, answer, choices}]
        end
    end
  end

  defp combat(kind, st, chosen, pairs, player, store) do
    ids = st.pending_prompt.options.candidates
    nodes = PremeMl.Native.State.build(Preme.Projection.for_player(st, player), [], store).nodes

    groups =
      ids
      |> Enum.group_by(fn id -> Map.drop(Map.fetch!(nodes, id), [:position]) end)
      |> Map.values()
      |> Enum.filter(&(length(&1) > 1))

    offered = MapSet.new(pairs, &elem(&1, 0))

    pairs =
      Enum.flat_map(pairs, fn {plan, w} ->
        variants =
          Enum.reduce(groups, [plan], fn group, plans ->
            limit = div(24, length(plans))

            if limit <= 1 do
              plans
            else
              for p <- plans, values <- arrange(Enum.map(group, &p[&1]), limit) do
                entries = Enum.reject(Enum.zip(group, values), &is_nil(elem(&1, 1)))
                Map.merge(Map.drop(p, group), Map.new(entries))
              end
            end
          end)

        if Enum.any?(variants, &(&1 != plan and MapSet.member?(offered, &1))) do
          [{plan, w}]
        else
          Enum.map(variants, &{&1, w / length(variants)})
        end
      end)

    {rows, _, _} =
      Enum.reduce(ids, {[], %{}, pairs}, fn id, {rows, prefix, remaining} ->
        actions = Enum.uniq(for {plan, _} <- pairs, do: plan[id])
        mass = Enum.sum_by(remaining, &elem(&1, 1))

        rows =
          if length(actions) > 1 and mass >= 1.0e-6 do
            odds =
              Map.new(actions, fn action ->
                weights = for {plan, w} <- remaining, plan[id] == action, do: w
                {action, Enum.sum(weights) / mass}
              end)

            [{kind, id, prefix, chosen[id], odds} | rows]
          else
            rows
          end

        {rows, Map.take(chosen, [id | Map.keys(prefix)]),
         Enum.filter(remaining, fn {p, _} -> p[id] == chosen[id] end)}
      end)

    Enum.reverse(rows)
  end

  # Generate distinct assignments lazily within the combat model's 24-plan cap.
  defp arrange([], _), do: [[]]

  defp arrange(values, limit) do
    Enum.uniq(values)
    |> Stream.flat_map(fn v ->
      Stream.map(arrange(List.delete(values, v), limit), &[v | &1])
    end)
    |> Enum.take(limit)
  end
end
