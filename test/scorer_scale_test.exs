defmodule PremeMl.ScorerScaleTest do
  use ExUnit.Case, async: false

  test "PremeMl.prob_to_score maps [0, 1] onto 0..4 scale" do
    assert PremeMl.prob_to_score(0) == 0.0
    assert PremeMl.prob_to_score(0.0) == 0.0
    assert_in_delta PremeMl.prob_to_score(0.5), 2.0, 1.0e-9
    assert PremeMl.prob_to_score(1) == 4.0
    assert PremeMl.prob_to_score(1.0) == 4.0
  end
end
