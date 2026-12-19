import Config

config :nx,
  default_backend: EXLA.Backend,
  default_defn_options: [compiler: EXLA]

config :exla,
  preferred_clients: [:host],
  clients: [
    host: [platform: :host]
  ]
