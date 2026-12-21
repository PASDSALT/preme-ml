defmodule PremeMl.Learn.Lesson03Test do
  use ExUnit.Case, async: true

  alias PremeMl.Learn.Lesson03

  test "masked_mean_pool_l2 pools only real tokens and produces unit L2 norm" do
    # Batch 1, Seq len 3, Dim 2: tokens 0 and 1 are real ([3, 0] and [3, 8] -> mean [3, 4], norm 5 -> [0.6, 0.8]);
    # token 2 is huge garbage padding [999, 999] with mask 0.0!
    hidden = Nx.tensor([[[3.0, 0.0], [3.0, 8.0], [999.0, 999.0]]], type: :f32)
    mask = Nx.tensor([[1.0, 1.0, 0.0]], type: :f32)

    emb = Lesson03.masked_mean_pool_l2(hidden, mask)
    assert Nx.shape(emb) == {1, 2}
    [x, y] = Nx.to_flat_list(emb)
    assert_in_delta x, 0.6, 1.0e-5
    assert_in_delta y, 0.8, 1.0e-5
  end

  test "fuse_text_embeddings computes exact cosine similarity and broadcasts obs_p" do
    # L2-normalized obs_e = [1, 0], opt_e = [[1, 0], [0, 1], [-1, 0]] -> cos_sim = [1.0, 0.0, -1.0]
    obs_e = Nx.tensor([[1.0, 0.0]], type: :f32)
    opt_e = Nx.tensor([[[1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]], type: :f32)
    obs_p = Nx.tensor([[10.0, 20.0]], type: :f32)
    opt_p = Nx.tensor([[[1.0], [2.0], [3.0]]], type: :f32)

    fused = Lesson03.fuse_text_embeddings(obs_e, opt_e, obs_p, opt_p)
    assert Nx.shape(fused) == {1, 3, 4}

    assert Nx.to_flat_list(fused[[0, 0, ..]]) == [1.0, 10.0, 20.0, 1.0]
    assert Nx.to_flat_list(fused[[0, 1, ..]]) == [2.0, 10.0, 20.0, 0.0]
    assert Nx.to_flat_list(fused[[0, 2, ..]]) == [3.0, 10.0, 20.0, -1.0]
  end

  test "normalize_text strips object IDs, collapses whitespace, and slices" do
    raw = "  Cast: [#147]   Mana Leak  {1}{U}  \n  Counter   target spell. "
    assert Lesson03.normalize_text(raw) == "Cast: Mana Leak {1}{U} Counter target spell."
    assert Lesson03.normalize_text("[#12] Pass priority", 4) == "Pass"
    assert Lesson03.normalize_text(nil) == ""
  end

  test "memoized_encode deduplicates misses, caches in ETS, and avoids redundant calls" do
    cache = :ets.new(:lesson03_cache_test, [:set, :public])
    {:ok, counter} = Agent.start_link(fn -> [] end)

    encoder_fn = fn missing ->
      Agent.update(counter, &[missing | &1])
      Enum.map(missing, fn txt -> [String.length(txt) * 1.0] end)
    end

    # First call: 2 unique texts after stripping object IDs [#10] and [#99]
    out1 =
      Lesson03.memoized_encode(cache, encoder_fn, [
        "Cast: [#10] Bolt",
        "Pass priority",
        "Cast: [#99] Bolt"
      ])

    assert out1 == [[10.0], [13.0], [10.0]]
    assert length(Agent.get(counter, & &1)) == 1
    assert length(hd(Agent.get(counter, & &1))) == 2

    # Second call with all cached texts (different object ID [#777]): ZERO encoder calls!
    out2 = Lesson03.memoized_encode(cache, encoder_fn, ["Cast: [#777] Bolt", "Pass priority"])
    assert out2 == [[10.0], [13.0]]
    assert length(Agent.get(counter, & &1)) == 1

    :ets.delete(cache)
    Agent.stop(counter)
  end
end
