defmodule PremeMl.FeaturesTest do
  use ExUnit.Case, async: true

  alias PremeMl.Features

  test "state_features is exact length 58 and strictly hidden-information safe" do
    base_proj = %{
      turn_number: 5,
      active_player_id: "seat1",
      phase: :precombat_main,
      step: :precombat_main,
      stack: [],
      combat: nil,
      battlefield: [
        %{controller_id: "seat1", types: [:land], tapped?: false},
        %{
          controller_id: "seat1",
          types: [:creature],
          power: 3,
          toughness: 3,
          tapped?: false,
          keywords: [:flying]
        },
        %{
          controller_id: "seat2",
          types: [:creature],
          power: 2,
          toughness: 2,
          tapped?: true,
          keywords: []
        }
      ],
      players: %{
        "seat1" => %{
          life: 18,
          hand: [
            %{types: [:land], mana_value: 0},
            %{types: [:instant], mana_value: 1}
          ],
          graveyard: [%{types: [:instant]}],
          library: %{count: 45}
        },
        "seat2" => %{
          life: 14,
          hand: [%{types: [:creature], mana_value: 7, name: "Secret Dragon"}],
          graveyard: [],
          library: %{count: 44}
        }
      }
    }

    v_broadcast = Features.state_features(base_proj, "seat1")
    assert length(v_broadcast) == Features.state_dim()
    assert Enum.all?(v_broadcast, &is_float/1)

    # Replacing opponent's hand card list with player-scoped %{count: 1} MUST yield identical vector!
    player_scoped = put_in(base_proj, [:players, "seat2", :hand], %{count: 1})
    v_scoped = Features.state_features(player_scoped, "seat1")
    assert v_broadcast == v_scoped

    # Changing opponent's secret card inside broadcast hand (same count=1) MUST yield identical vector!
    alt_secret =
      put_in(base_proj, [:players, "seat2", :hand], [
        %{types: [:land], mana_value: 0, name: "Island"}
      ])

    assert v_broadcast == Features.state_features(alt_secret, "seat1")
  end

  test "featurize_options extracts tactical tags and relative features cleanly" do
    proj = %{
      turn_number: 4,
      active_player_id: "seat1",
      phase: :precombat_main,
      step: :precombat_main,
      stack: [],
      battlefield: [
        %{controller_id: "seat1", types: [:land], tapped?: false},
        %{controller_id: "seat1", types: [:land], tapped?: false}
      ],
      players: %{
        "seat1" => %{life: 20, hand: [], graveyard: [], library: %{count: 48}},
        "seat2" => %{life: 3, hand: %{count: 3}, graveyard: [], library: %{count: 48}}
      }
    }

    opts = [
      "Cast Lightning Bolt {R} (instant) — [LETHAL — WINS THE GAME!]",
      "Pass priority"
    ]

    {s_vec, rows} = Features.featurize_options(proj, "seat1", :priority, opts)
    assert length(s_vec) == Features.state_dim()
    assert length(rows) == 2
    assert Enum.all?(rows, &(length(&1) == Features.combined_dim()))
  end
end
