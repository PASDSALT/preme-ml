defmodule PremeMl.Native.Application do
  @moduledoc false
  use Application

  @impl true
  def start(_type, _args) do
    PremeMl.Native.PremeCompat.check!()
    Supervisor.start_link([], strategy: :one_for_one, name: PremeMl.Native.Supervisor)
  end
end
