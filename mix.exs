defmodule PremeMl.MixProject do
  use Mix.Project

  def project do
    [
      app: :preme_ml,
      version: "0.1.0",
      elixir: "~> 1.20",
      start_permanent: Mix.env() == :prod,
      deps: deps()
    ]
  end

  def application do
    [
      extra_applications: [:logger, :crypto]
    ]
  end

  defp agents_dependency do
    case System.get_env("PREME_AGENTS_PATH") do
      path when is_binary(path) and path != "" ->
        {:preme_agents, path: Path.expand(path)}

      _ ->
        {:preme_agents,
         git: "https://github.com/PASDSALT/preme-agents.git",
         ref: "e4098fb864d70dd227c80d333556176cfbd8ad54"}
    end
  end

  defp deps do
    [
      agents_dependency(),
      {:preme_native, path: "native"},
      {:nx, ">= 0.9.0"},
      {:exla, ">= 0.9.0"},
      {:axon, ">= 0.7.0"},
      {:polaris, ">= 0.1.0"},
      {:scholar, ">= 0.3.0"},
      {:bumblebee, ">= 0.6.0"},
      {:jason, "~> 1.4"}
    ]
  end
end
