defmodule Mix.Tasks.PremeMl.Learn do
  @shortdoc "Check hands-on exercises (or reference solutions) for the preme-ml ML curriculum"
  @moduledoc """
  Runs automated ExUnit checks for the hands-on Elixir/Nx exercises in `learn/`.

  ## Examples

      # List all 10 lessons and their exercise files
      mix preme_ml.learn --list

      # Verify your implementation for Lesson 00
      mix preme_ml.learn --lesson 0

      # Verify all 10 exercises
      mix preme_ml.learn

      # Run the test suite against the reference solutions
      mix preme_ml.learn --solutions
      mix preme_ml.learn --lesson 5 --solutions

      # Force pure-Elixir Nx.BinaryBackend + Nx.Defn.Evaluator (skip EXLA JIT)
      mix preme_ml.learn --lesson 2 --evaluator

  ## Options

    * `--lesson N` — lesson number `0..9` (repeatable; omit to run all lessons)
    * `--solutions` — verify `learn/solutions/` instead of `learn/exercises/`
    * `--list` — print the curriculum map and exit
    * `--evaluator` — run on `Nx.BinaryBackend` + `Nx.Defn.Evaluator` without starting EXLA
  """

  use Mix.Task

  @lessons [
    {0, "00_foundations_and_stack.md", "Foundations, Features, Leakage, Nx & Linear Alg."},
    {1, "01_classical_linear_models.md", "Rung 1: Linear Models, Logs, Logits & KL"},
    {2, "02_neural_networks_and_sets.md", "Rung 2: Neural Nets, Gradients & Set-Context"},
    {3, "03_pretrained_embeddings.md", "Rung 3: Pretrained Embeddings (BumblebeeBot)"},
    {4, "04_tactical_search.md",
     "Rung 4: Tactical Search & Combat Minimax (IsmctsBot — retired, git b2c6209)"},
    {5, "05_entity_attention.md", "Rung 5: Entity-Attention Transformers (EntityBot)"},
    {6, "06_mcts_and_super_teacher.md",
     "Rung 6: Multi-Ply MCTS & Super-Teacher (MctsBot — retired, git b2c6209)"},
    {7, "07_structural_grounding.md", "Rung 7: Structural Grounding & OOD (EntityLinkBot)"},
    {8, "08_zero_imitation_pure_rl.md", "Zero-Imitation Pure RL (PureRl — retired, git b2c6209)"},
    {9, "09_evaluation_and_engineering.md", "Evaluation, Binomial Stats, DeckLab & Streaming"}
  ]

  @impl Mix.Task
  def run(argv) do
    {opts, _args, invalid} =
      OptionParser.parse(argv,
        strict: [
          lesson: [:integer, :keep],
          solutions: :boolean,
          list: :boolean,
          evaluator: :boolean
        ]
      )

    if invalid != [] do
      Mix.raise("Invalid options: #{inspect(invalid)}")
    end

    if Keyword.get(opts, :list, false) do
      print_list()
      :ok
    else
      selected = select_lessons(Keyword.get_values(opts, :lesson))
      use_solutions? = Keyword.get(opts, :solutions, false)
      use_evaluator? = Keyword.get(opts, :evaluator, false)

      boot_runtime!(use_evaluator?)

      mode_dir = if use_solutions?, do: "solutions", else: "exercises"
      mode_label = if use_solutions?, do: "reference solutions", else: "exercises"

      Mix.shell().info(
        "\n[preme_ml.learn] Checking #{length(selected)} lesson(s) (#{mode_label})..."
      )

      ExUnit.start(autorun: false)

      Enum.each(selected, fn num ->
        pad = String.pad_leading(Integer.to_string(num), 2, "0")
        impl_path = Path.join(["learn", mode_dir, "lesson_#{pad}.ex"])
        test_path = Path.join(["learn", "test", "lesson_#{pad}_test.exs"])

        unless File.exists?(impl_path) do
          Mix.raise("Missing implementation file: #{impl_path}")
        end

        unless File.exists?(test_path) do
          Mix.raise("Missing test file: #{test_path}")
        end

        Code.compile_file(impl_path)
        Code.require_file(test_path)
      end)

      case ExUnit.run() do
        %{failures: 0, excluded: _} ->
          :ok

        %{failures: f} ->
          Mix.raise("#{f} exercise test(s) failed.")
      end
    end
  end

  defp boot_runtime!(true) do
    Mix.Task.run("compile")

    for app <- [:nx, :polaris, :axon, :scholar] do
      {:ok, _} = Application.ensure_all_started(app)
    end

    Nx.global_default_backend(Nx.BinaryBackend)
    Nx.Defn.global_default_options(compiler: Nx.Defn.Evaluator)
    :ok
  end

  defp boot_runtime!(false) do
    Mix.Task.run("app.start")
    :ok
  end

  defp select_lessons([]), do: Enum.map(@lessons, &elem(&1, 0))

  defp select_lessons(nums) do
    valid = MapSet.new(Enum.map(@lessons, &elem(&1, 0)))

    Enum.each(nums, fn n ->
      unless MapSet.member?(valid, n) do
        Mix.raise("Unknown lesson #{n}. Valid lesson numbers are 0..9.")
      end
    end)

    Enum.uniq(nums)
  end

  defp print_list do
    Mix.shell().info("\nPREME ML Curriculum (start with learn/README.md):\n")

    Enum.each(@lessons, fn {num, file, title} ->
      pad = String.pad_leading(Integer.to_string(num), 2, "0")

      Mix.shell().info(
        "  Lesson #{pad} | #{String.pad_trailing(title, 76)} | learn/lessons/#{file}"
      )
    end)

    Mix.shell().info(
      "\nNote: Lessons 04, 06, and 08 teach retired modules removed from lib/ (preserved in git at b2c6209); their self-contained exercises still run.\n" <>
        "Run `mix preme_ml.learn --lesson 0` to check your first exercise.\n"
    )
  end
end
