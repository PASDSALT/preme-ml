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

  defp deps do
    [
      {:preme,
       git: "https://github.com/PASDSALT/preme.git",
       ref: "6545078f72023d371acb2dc9779df73dedef97ba",
       override: true},
      {:preme_agents,
       git: "https://github.com/PASDSALT/preme-agents.git",
       ref: "5f0dc81c3fc34c40dae17aa1cd84d75a297acaaf"},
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
