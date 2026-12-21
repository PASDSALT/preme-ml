defmodule PremeMl.Learn.Lesson06 do
  @moduledoc """
  Lesson 06 Exercises — Multi-Ply PUCT MCTS, Virtual Loss, Belief Weights & Product-of-Experts (`MctsBot`, `EntityBot`).

  Run the checker with:

      mix preme_ml.learn --lesson 6
  """

  @doc """
  Selects `{key, child}` from `node` (`%{actor: actor, visits: total_n, children: %{k => %{n, w, vl, p}}}`)
  maximizing Minimax PUCT:

    * `eff_n = ch.n + ch.vl`
    * `q = if eff_n > 0.0, do: ch.w / eff_n, else: 0.5`
    * `val_term = if actor == viewer_id, do: q, else: 1.0 - q`
    * `score = val_term + c_puct * ch.p * :math.sqrt(max(total_n, 1.0)) / (1.0 + eff_n)`
  """
  @spec select_puct_child(map(), String.t(), float()) :: {term(), map()}
  def select_puct_child(_node, _viewer_id, _c_puct) do
    raise "TODO: implement Lesson06.select_puct_child/3"
  end

  @doc """
  Applies temporary virtual loss `vl` to `node_id` and child `key` inside `tree`:
    * increments `node.visits` by `vl`
    * increments `child.vl` by `vl`
  """
  @spec apply_virtual_loss(map(), term(), term(), float()) :: map()
  def apply_virtual_loss(_tree, _node_id, _key, _vl) do
    raise "TODO: implement Lesson06.apply_virtual_loss/4"
  end

  @doc """
  Backpropagates `(weight, value)` along `path` (`[{node_id, key}, ...]`),
  simultaneously undoing virtual loss `vl`:
    * `node.visits = max(node.visits - vl + weight, 0.0)`
    * `child.vl = max(child.vl - vl, 0.0)`
    * `child.n = child.n + weight`
    * `child.w = child.w + weight * value`
  """
  @spec backprop(map(), [{term(), term()}], float(), float(), float()) :: map()
  def backprop(_tree, _path, _weight, _value, _vl) do
    raise "TODO: implement Lesson06.backprop/5"
  end

  @doc """
  Computes legal open-mana belief weight for a determinized world `world`
  (`%{opp_hand: [%{types: [...], keywords: [...]}]}`):

    * If `opp_holding_open_mana? == false`, return `1.0`.
    * If `true`, return `1.25` if any card in `world.opp_hand` has `:instant in types`
      or `:flash in keywords`, else `0.85`.
  """
  @spec world_belief_weight(map(), boolean()) :: float()
  def world_belief_weight(_world, _opp_holding_open_mana?) do
    raise "TODO: implement Lesson06.world_belief_weight/2"
  end

  @doc """
  Weighted Product-of-Experts log-probability pooling across `weighted_probs`
  (`[{%{key => prob}, weight}, ...]`):

    1. Normalize weights so they sum to `1.0`.
    2. For each key, compute `logit_k = sum_m w_m * log(max(p_{m,k}, 1.0e-7))`.
    3. Return overflow-safe softmax probability map `%{key => prob}` summing to `1.0`.
  """
  @spec blend_choice_probs([{map(), number()}]) :: map()
  def blend_choice_probs(_weighted_probs) do
    raise "TODO: implement Lesson06.blend_choice_probs/1"
  end
end
