defmodule PremeMl.RowCheck do
  @moduledoc "Checks a complete replay directory and binds its exact rows to a local receipt."
  alias PremeMl.RecordingGate
  defdelegate check!(bundle, replay, store, rows), to: PremeMl.RowVerifier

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

        try do
          [bp] = Path.wildcard(Path.join([dir, "ledger", "repro", id, "findings", "*.etf"]))
          bundle = bp |> File.read!() |> :erlang.binary_to_term()
          {:ok, raw} = PremeAgents.Replay.load(path)

          for {_, seat} <- raw.seats,
              seat.backend not in [:local, :heuristic, "local", "heuristic"] do
            raise ArgumentError, "hosted teachers unsupported, local teachers only"
          end

          certify =
            if mode == :fixture,
              do: &RecordingGate.certify_fixture/3,
              else: &RecordingGate.certify/3

          key = {raw.matchup_id, raw.seed, Enum.map(bundle.attempts, &{&1.player_id, &1.action})}

          case certify.(path, bp, store) do
            {:error, :non_decisive} ->
              game = %{
                file: Path.basename(path),
                sha256: RecordingGate.fingerprint(File.read!(path)),
                verification: verification(path),
                skipped: :no_winner,
                rows: 0,
                kinds: %{}
              }

              {game, [], [], key}

            {:error, why} ->
              raise ArgumentError, "recording refused #{inspect(why)}"

            :ok ->
              {:ok, replay, source} = source(mode, path, digest)

              result =
                PremeMl.NativeNN.TeacherBridge.build_game!(replay, suite)

              # Compute the deal assignment independently of the bridge.
              validation? = :erlang.phash2({replay.matchup_id, replay.seed}, 10) == 0

              {rows, other} =
                if validation?,
                  do: {result.val_rows, result.train_rows},
                  else: {result.train_rows, result.val_rows}

              unless other == [], do: raise("wrong split for #{id}")
              check!(bundle, replay, store, rows)

              game = %{
                file: Path.basename(path),
                sha256: source.replay_sha256,
                rows: length(rows),
                kinds: Enum.frequencies_by(rows, & &1.request.kind),
                verification: verification(path)
              }

              {game, result.train_rows, result.val_rows, key}
          end
        rescue
          e in ArgumentError -> raise ArgumentError, "#{id} #{Exception.message(e)}"
          e -> raise "#{id} #{Exception.message(e)}"
        end
      end

    if length(Enum.uniq_by(batches, &elem(&1, 3))) != length(batches),
      do: raise(ArgumentError, "duplicate game in batch")

    games = Enum.map(batches, &elem(&1, 0))
    if games == [], do: raise("no checked teacher rows")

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

  defp source(mode, path, digest) when mode in [:fixture, "fixture"],
    do: RecordingGate.load_fixture_source(path, digest)

  defp source(_, path, digest), do: RecordingGate.load_source(path, digest)

  defp verification(path), do: RecordingGate.fingerprint(File.read!(path <> ".verification.json"))

  def load!(dir, store), do: read_batch!(dir, store, "verified")
  @doc false
  def load_fixture!(dir, store), do: read_batch!(dir, store, "fixture")

  defp read_batch!(dir, store, mode) do
    digest = Preme.CardStore.snapshot_digest(store)

    {current, _} = checkout()

    with {:ok, json} <- File.read(Path.join(dir, @receipt)),
         {:ok,
          %{
            "mode" => ^mode,
            "version" => 2,
            "games" => [_ | _] = games,
            "store_digest" => ^digest,
            "commit" => ^current
          } = stamp} <- Jason.decode(json),
         true <-
           mode == "fixture" or
             stamp["clean"] == true,
         true <- Enum.map(games, & &1["file"]) == Enum.map(paths(dir), &Path.basename/1),
         {:ok, bytes} <- File.read(Path.join(dir, @rows)),
         true <- RecordingGate.fingerprint(bytes) == stamp["rows_sha256"] do
      for g <- games do
        path = Path.join([dir, "replays", g["file"]])

        valid =
          case g["skipped"] do
            "no_winner" ->
              g["rows"] == 0 and RecordingGate.fingerprint(File.read!(path)) == g["sha256"]

            nil ->
              match?(
                {:ok, _, %{replay_sha256: hash}} when hash == :erlang.map_get("sha256", g),
                source(mode, path, digest)
              )

            _ ->
              false
          end

        unless valid and verification(path) == g["verification"],
          do: raise(ArgumentError, "stale row check for #{path}")
      end

      :erlang.binary_to_term(bytes)
    else
      _ -> raise ArgumentError, "missing, dirty or stale row check for #{dir}"
    end
  end
end
