# Updating the personal Herdr app

`Daedie-git/herdr-app:master` mirrors `herdrdev/herdr-app:master` without local changes. `daedie` is the personal branch for this update. The Nix installer follows the branch named in `scripts/install-herdr-app.sh`, not the fork's default. Publishing to that configured branch schedules installation; test first. The app talks to the existing core. Do not restart either process to update the app.

## What to preserve

The reference is the installed `0c292f8c` (a descendant of the running `c19618ae`), not just the older replay merge `d40d5aa9`.

1. Link Ghostty with LLVM's intact compiler runtime on ELF targets. Keep upstream's separate source copy and Kitty upload patch.
2. Translate arrow-bound readline word moves for Windows consoles. Keep upstream clipboard shortcuts. The old Ctrl+V experiment was reverted before deployment; don't bring it back.
3. Follow coordinator activity in both Agents lists, hide completed helpers and avoid duplicate names.
4. Recover labeled agent sessions when a kept local terminal comes back as a new shell. Leave programs still running in the core alone.
5. Play local video in mods, including looping, seeking, CUDA scaling and software recovery. Keep the driver cache and single-axis scaling fixes.
6. Allow a pane mod to cover the terminal except for a chosen number of bottom rows. Compare painted rows in screen order: upstream reuses drawings even when they move.
7. Refuse saved display `:0` and require a live `:0` lock before starting Weston. This does not verify ownership of other display numbers.
8. On Linux, allow for time waiting to be scheduled during mod rendering, still bounding elapsed time and work on the CPU.

## Move to a newer master

1. Fetch both repositories. Verify the fork's master is an ancestor of upstream master and the deployed branch has not moved. Stop on divergence; never force an update.
2. Start a **new** branch at the new upstream master. Replay the old personal commits in order from the merge base with upstream. Skip a patch only after verifying the upstream behavior. Fold conflict adaptations into their respective commits, update this list, and compare the two series with `git range-diff`.
3. Initialize the pinned Ghostty submodule. Run `just test` on Linux, check both generated API locks, and build `cargo build --locked --release --bin herdr-app` with the deployment toolchain. Check mods on a private display with a private home and core. Replace only the test window; verify terminal identity, session recovery, both Agents lists, video, pane covers, word moves and sidebar renders under contention. Check the sandbox display guard. Review the complete series.
4. Fast-forward the fork's master only. Publish the tested series under a fresh name and have the deployment owner switch the branch in `scripts/install-herdr-app.sh` in the Nix configuration. Keep the previous branch for rollback. Verify the installed revision and leave the running desktop and core alone.
