import Config

config :nx,
  default_backend: EXLA.Backend,
  default_defn_options: [compiler: EXLA]

config :exla,
  preferred_clients: [:cuda, :host],
  clients: [
    cuda: [platform: :cuda, preallocate: false],
    host: [platform: :host]
  ]
