defmodule PremeMl.Learn.Lesson05Test do
  use ExUnit.Case, async: true

  alias PremeMl.Learn.Lesson05

  test "entity_text masks opponent face-down morphs and strips card names" do
    morph = %{
      name: "Exalted Angel",
      controller_id: "seat2",
      face_down?: true,
      types: [:creature],
      subtypes: ["Angel"],
      keywords: [:flying, :lifelink],
      abilities: [%{from_keyword?: false, text: "Whenever Exalted Angel deals damage..."}]
    }

    assert Lesson05.entity_text(:opp_bf, morph, "seat1") == "creature face-down 2/2"
    # Own face-down morph is NOT masked to the owner!
    assert Lesson05.entity_text(:my_bf, %{morph | controller_id: "seat1"}, "seat1") =~ "CARD"

    plating = %{
      name: "Cranial Plating",
      controller_id: "seat1",
      types: [:artifact],
      subtypes: ["Equipment"],
      keywords: [:equip],
      abilities: [
        %{from_keyword?: true, text: "Equip {1}"},
        %{from_keyword?: false, text: "Attach Cranial Plating to target creature."}
      ]
    }

    txt = Lesson05.entity_text(:my_bf, plating, "seat1")
    refute String.contains?(txt, "Cranial Plating")
    assert txt == "artifact | Equipment | equip | Attach CARD to target creature."
  end

  test "multi_head_attn supports both self-attention and cross-attention with key masking" do
    # 1 batch, 1 query, 3 keys (key 2 is masked out!), D=4, H=2
    # Make query align strongly with key 1 (and weakly with key 0), while key 2 is huge garbage
    q = Nx.tensor([[[0.0, 10.0, 0.0, 10.0]]], type: :f32)

    k =
      Nx.tensor([[[10.0, 0.0, 10.0, 0.0], [0.0, 10.0, 0.0, 10.0], [0.0, 100.0, 0.0, 100.0]]],
        type: :f32
      )

    v =
      Nx.tensor([[[1.0, 1.0, 1.0, 1.0], [5.0, 6.0, 7.0, 8.0], [999.0, 999.0, 999.0, 999.0]]],
        type: :f32
      )

    mask = Nx.tensor([[1.0, 1.0, 0.0]], type: :f32)

    out = Lesson05.multi_head_attn(q, k, v, mask, num_heads: 2)
    assert Nx.shape(out) == {1, 1, 4}

    for {actual, expected} <- Enum.zip(Nx.to_flat_list(out), [5.0, 6.0, 7.0, 8.0]) do
      assert_in_delta actual, expected, 1.0e-3
    end
  end

  test "pool_cls_and_entities pools [CLS, mean, max] and safely zeroes empty entity boards" do
    # Batch 0 has 2 valid negative entities; Batch 1 has ZERO valid entities!
    tokens =
      Nx.tensor(
        [
          [[1.0, 2.0], [-2.0, -4.0], [-6.0, -2.0], [99.0, 99.0]],
          [[3.0, 4.0], [5.0, 6.0], [7.0, 8.0], [9.0, 10.0]]
        ],
        type: :f32
      )

    full_mask = Nx.tensor([[1.0, 1.0, 1.0, 0.0], [1.0, 0.0, 0.0, 0.0]], type: :f32)

    pooled = Lesson05.pool_cls_and_entities(tokens, full_mask)
    assert Nx.shape(pooled) == {2, 6}

    # Row 0: cls=[1,2], mean=[-4,-3], max=[-2,-2]
    assert Enum.zip(Nx.to_flat_list(pooled[[0, ..]]), [1.0, 2.0, -4.0, -3.0, -2.0, -2.0])
           |> Enum.all?(fn {a, e} -> abs(a - e) < 1.0e-5 end)

    # Row 1: cls=[3,4], mean=[0,0], max=[0,0] (NOT -1e9!)
    assert Enum.zip(Nx.to_flat_list(pooled[[1, ..]]), [3.0, 4.0, 0.0, 0.0, 0.0, 0.0])
           |> Enum.all?(fn {a, e} -> abs(a - e) < 1.0e-5 end)
  end

  test "build_vocab_lookup reserves index 0 for padding and gather_embeddings materializes {B, L, D}" do
    entries = [{"Bolt", [1.0, 2.0, 3.0]}, {"Wrath", [4.0, 5.0, 6.0]}]
    {vocab_map, vocab_t} = Lesson05.build_vocab_lookup(entries, 3)

    assert vocab_map == %{"Bolt" => 1, "Wrath" => 2}
    assert Nx.shape(vocab_t) == {3, 3}
    assert Nx.to_flat_list(vocab_t[[0, ..]]) == [0.0, 0.0, 0.0]

    ids = Nx.tensor([[1, 2, 0], [2, 0, 0]], type: :s32)
    embs = Lesson05.gather_embeddings(vocab_t, ids)
    assert Nx.shape(embs) == {2, 3, 3}
    assert Nx.to_flat_list(embs[[0, 0, ..]]) == [1.0, 2.0, 3.0]
    assert Nx.to_flat_list(embs[[0, 2, ..]]) == [0.0, 0.0, 0.0]
    assert Nx.to_flat_list(embs[[1, 0, ..]]) == [4.0, 5.0, 6.0]
  end
end
