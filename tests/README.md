# Test Suite Notes

The default suite is deterministic and offline. Pytest is configured with
`--strict-markers` and skips tests marked `gpu` or `live_model` by default.

Existing unit tests are order-independent by construction:

- Each API test receives fresh `Settings`, `AppClients`, fake services, and a
  temporary docs directory from the `app_client` fixture.
- Core tests construct fresh fakes inside each test and use `tmp_path` for file
  system state.
- The shared fakes keep state on the fake instance, not in module-level globals.

A random-order plugin is not installed in the locked test environment, so P0-T3
verification runs the unit suite twice rather than selecting a random-order run.
