defmodule PremeNative.MixProject do
  use Mix.Project

  def project do
    [
      app: :preme_native,
      version: "0.1.0",
      elixir: "~> 1.20",
      deps: [preme_dependency()]
    ]
  end

  def application do
    [
      mod: {PremeMl.Native.Application, []}
    ]
  end

  defp preme_dependency do
    case System.get_env("PREME_PATH") do
      path when is_binary(path) and path != "" ->
        {:preme, path: Path.expand(path), override: true}

      _ ->
        {:preme,
         git: "https://github.com/PASDSALT/preme.git",
         ref: "2a308c8467c4affc30fd6fb053c58915cf3e6d30"}
    end
  end
end
