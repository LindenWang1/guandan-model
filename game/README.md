# The Game's Rules and Built-In AI (Pinned Copy)

These four files are exact, unmodified copies from the Guandan game repository
([LindenWang1/guandan](https://github.com/LindenWang1/guandan)), version 3.5.1,
commit `630b460`. Every agent in this project uses them, so the search agent, the
self-play agent and the four built-in AI levels all play by the very same rules
as the website.

| File | What it is |
| --- | --- |
| `dist/engine.js` | Rules engine: legal combinations, wild cards, bombs, tribute, levels; Beginner, Medium and Hard AI |
| `dist/expert-ai.js` | Expert AI |
| `dist/scorebook.js` | Score keeping used by the engine |
| `ai/arena.mjs` | The game's AI arena (seeded random numbers, duplicate matches) |

`tests/game-copy.test.mjs` checks the SHA-256 of each file, so any change to the
rules here is caught. To update to a newer game version, copy the four files
from the game repository and update the hashes in that test.
