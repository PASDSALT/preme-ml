defmodule PremeMl.Learn.Lesson06 do
  @moduledoc """
  Reference solution for Lesson 06 — Multi-Ply PUCT MCTS, Virtual Loss, Belief Weights & Product-of-Experts.
  """

  @spec select_puct_child(map(), String.t(), float()) :: {term(), map()}
  def select_puct_child(%{actor: actor, visits: total_n, children: children}, viewer_id, c_puct) do
    sqrt_n = :math.sqrt(max(total_n, 1.0))
    maximize? = actor == viewer_id

    Enum.max_by(children, fn {_k, ch} ->
      eff_n = ch.n + ch.vl
      q = if eff_n > 0.0, do: ch.w / eff_n, else: 0.5
      val_term = if maximize?, do: q, else: 1.0 - q
      val_term + c_puct * ch.p * sqrt_n / (1.0 + eff_n)
    end)
  end

  @spec apply_virtual_loss(map(), term(), term(), float()) :: map()
  def apply_virtual_loss(tree, node_id, key, vl) do
    update_in(tree, [node_id], fn node ->
      %{
        node
        | visits: node.visits + vl,
          children: Map.update!(node.children, key, fn ch -> %{ch | vl: ch.vl + vl} end)
      }
    end)
  end

  @spec backprop(map(), [{term(), term()}], float(), float(), float()) :: map()
  def backprop(tree, path, weight, value, vl) do
    Enum.reduce(path, tree, fn {node_id, key}, t_acc ->
      update_in(t_acc, [node_id], fn node ->
        %{
          node
          | visits: max(node.visits - vl + weight, 0.0),
            children:
              Map.update!(node.children, key, fn ch ->
                %{
                  ch
                  | vl: max(ch.vl - vl, 0.0),
                    n: ch.n + weight,
                    w: ch.w + weight * value
                }
              end)
        }
      end)
    end)
  end

  @spec world_belief_weight(map(), boolean()) :: float()
  def world_belief_weight(_world, false), do: 1.0

  def world_belief_weight(%{opp_hand: opp_hand}, true) do
    has_instant_or_flash? =
      Enum.any?(opp_hand || [], fn card ->
        :instant in (Map.get(card, :types, []) || []) or
          :flash in (Map.get(card, :keywords, []) || [])
      end)

    if has_instant_or_flash?, do: 1.25, else: 0.85
  end

  @spec blend_choice_probs([{map(), number()}]) :: map()
  def blend_choice_probs([{first_probs, _} | _] = weighted_probs) do
    total_w =
      weighted_probs
      |> Enum.reduce(0.0, fn {_p, w}, acc -> acc + w end)
      |> max(1.0e-9)

    norm = Enum.map(weighted_probs, fn {p, w} -> {p, w / total_w} end)
    keys = first_probs |> Map.keys() |> Enum.sort()

    logits =
      Map.new(keys, fn k ->
        l =
          Enum.reduce(norm, 0.0, fn {probs, w}, acc ->
            p = Map.get(probs, k, 1.0e-5)
            acc + w * :math.log(max(p, 1.0e-7))
          end)

        {k, l}
      end)

    max_l = logits |> Map.values() |> Enum.max()
    exps = Map.new(logits, fn {k, l} -> {k, :math.exp(max(l - max_l, -30.0))} end)
    sum_e = exps |> Map.values() |> Enum.sum()
    Map.new(exps, fn {k, e} -> {k, e / sum_e} end)
  end
end
