defmodule PremeMl.Learn.Lesson07Test do
  use ExUnit.Case, async: true

  alias PremeMl.Learn.Lesson07

  test "compute_option_entity_links_sparse binds source, target, and hand_cast while ignoring hidden morphs" do
    safe_names = ["Sheoldred, the Apocalypse", "", "Go for the Throat"]
    zone_tags = [:opp_bf, :opp_bf, :my_hand]

    opts = [
      "Cast Go for the Throat targeting Sheoldred, the Apocalypse",
      "Target: Sheoldred, the Apocalypse",
      "Pass priority"
    ]

    links = Lesson07.compute_option_entity_links_sparse(opts, safe_names, zone_tags)

    # Option 0: Go for the Throat = mentioned(1) + source(2) + hand_cast(8) = 11
    assert {0, 2, 11} in links
    # Option 0: Sheoldred = mentioned(1) + target(4) = 5
    assert {0, 0, 5} in links
    # Option 1 ("Target: ..."): explicit target opt -> mentioned(1) + target(4) = 5 (NOT source!)
    assert {1, 0, 5} in links
    # Hidden morph slot 1 ("") NEVER links to anything, and Pass priority links to nothing
    refute Enum.any?(links, fn {_k, e, _m} -> e == 1 end)
    refute Enum.any?(links, fn {k, _e, _m} -> k == 2 end)
  end

  test "pack_links_u8 and unpack_links_u8 round-trip 4-bit structural flags cleanly" do
    sparse = [{0, 2, 11}, {0, 0, 5}]
    packed = Lesson07.pack_links_u8(sparse, 3, 4)
    assert Nx.type(packed) == {:u, 8}
    assert Nx.shape(packed) == {1, 3, 4}

    unpacked = Lesson07.unpack_links_u8(packed)
    assert Nx.type(unpacked) == {:f, 32}
    assert Nx.shape(unpacked) == {1, 3, 4, 4}

    # 11 = 1 + 2 + 8 -> [1, 1, 0, 1]
    assert Nx.to_flat_list(unpacked[[0, 0, 2, ..]]) == [1.0, 1.0, 0.0, 1.0]
    # 5 = 1 + 4 -> [1, 0, 1, 0]
    assert Nx.to_flat_list(unpacked[[0, 0, 0, ..]]) == [1.0, 0.0, 1.0, 0.0]
    # Unlinked slot -> [0, 0, 0, 0]
    assert Nx.to_flat_list(unpacked[[0, 2, 0, ..]]) == [0.0, 0.0, 0.0, 0.0]
  end

  test "link_multi_head_attn steers attention directly to linked entity even with zero Q/K dot products" do
    # Zero Q and K -> uniform scores BEFORE link bias!
    # Entities: [CLS=[0,0], E0=[10,20], E1=[30,40]], K=1 option, E=2 entities, H=2 heads, D=2
    q = Nx.broadcast(0.0, {1, 1, 2}) |> Nx.as_type(:f32)
    k = Nx.broadcast(0.0, {1, 3, 2}) |> Nx.as_type(:f32)
    v = Nx.tensor([[[0.0, 0.0], [10.0, 20.0], [30.0, 40.0]]], type: :f32)
    mask = Nx.tensor([[1.0, 1.0, 1.0]], type: :f32)

    # Head 0 strongly biases E0 (+20); Head 1 strongly biases E1 (+20)
    # link_bias_e shape: {B=1, K=1, E=2, H=2}
    link_bias_e = Nx.tensor([[[[20.0, 0.0], [0.0, 20.0]]]], type: :f32)

    out = Lesson07.link_multi_head_attn(q, k, v, mask, link_bias_e, num_heads: 2)
    assert Nx.shape(out) == {1, 1, 2}

    # Head 0 grabs dim 0 of E0 (10.0); Head 1 grabs dim 1 of E1 (40.0)!
    [d0, d1] = Nx.to_flat_list(out)
    assert_in_delta d0, 10.0, 1.0e-3
    assert_in_delta d1, 40.0, 1.0e-3
  end

  test "gather_linked_entities extracts exact source & target entity embeddings and stays zero on Pass" do
    # ent_tokens: {B=1, 1 + E=3, D=2} -> CLS=[9,9], E0=[1,2], E1=[3,4]
    ent_tokens = Nx.tensor([[[9.0, 9.0], [1.0, 2.0], [3.0, 4.0]]], type: :f32)

    # K=2 options:
    # Option 0: E1 is source, E0 is target
    # Option 1 ("Pass priority"): zero links -> MUST return [0,0,0,0] (NO NaN!)
    opt_links =
      Nx.tensor(
        [
          [
            [[1.0, 0.0, 1.0, 0.0], [1.0, 1.0, 0.0, 1.0]],
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]
          ]
        ],
        type: :f32
      )

    gathered = Lesson07.gather_linked_entities(ent_tokens, opt_links)
    assert Nx.shape(gathered) == {1, 2, 4}

    # Option 0: [src=E1([3,4]), tgt=E0([1,2])]
    assert Nx.to_flat_list(gathered[[0, 0, ..]]) == [3.0, 4.0, 1.0, 2.0]
    # Option 1: [0, 0, 0, 0]
    assert Nx.to_flat_list(gathered[[0, 1, ..]]) == [0.0, 0.0, 0.0, 0.0]
  end
end
