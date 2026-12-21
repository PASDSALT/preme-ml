defmodule PremeNative.MixProject do
  use Mix.Project

  def project do
    [
      app: :preme_native,
      version: "0.1.0",
      elixir: "~> 1.20",
      deps: [
        {:preme,
         git: "https://github.com/PASDSALT/preme.git",
         ref: "6545078f72023d371acb2dc9779df73dedef97ba"}
      ]
    ]
  end
end
