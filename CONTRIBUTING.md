# Contributing

Thanks for helping make KV caching easier to learn!

## Setup

No build step. Clone the repo and open `index.html`, or run `npm start` and visit http://localhost:8000.

## Where things live

- **Simulation logic** → `js/core.js`. Keep it pure: no DOM access, and return new frozen state objects.
- **UI** → `js/app.js` (reads controls, renders state) and `css/style.css`.
- **Tests** → `tests/core.test.js` (JavaScript) and `python/test_kv_cache_demo.py` (Python).

## Before you open a pull request

1. Add or update tests for any logic change in `core.js`.
2. Run `npm test` and `cd python && pytest`. Both must pass.
3. Check the page in a browser in light and dark mode, and at phone width (~390 px).
4. Keep language beginner-friendly: short sentences, explain every term once.

## Adding an eviction policy

1. Add its name to `POLICIES` in `js/core.js` and handle it in `applyEviction`.
2. Add an `<option>` to the `#pol` select in `index.html`.
3. Add tests: the cache must never exceed the budget, and the kept tokens must be the ones you expect.
