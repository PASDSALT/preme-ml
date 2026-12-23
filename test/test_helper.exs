ExUnit.start()

stamp = PremeAgents.Provenance.current()

Application.put_env(:preme_ml, :recording_test_revisions, %{
  preme: [stamp.preme_rev],
  preme_agents: [stamp.preme_agents_rev]
})

Application.put_env(:preme_agents, :recording_fixtures, true)
