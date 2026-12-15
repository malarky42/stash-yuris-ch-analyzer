# Yuri's CH Analyzer

Generate a funscript from a recurring cue in a scene’s audio. The plugin compares separated excerpts, learns a shared sound, then scans the recording from the beginning. It works without a visible beat bar or a reference script.

## Install in Stash

1. In **Settings → Plugins**, add a plugin source named **Yuri’s CH Analyzer**. Use a unique local directory such as `yuris-ch` and this source URL.

       https://raw.githubusercontent.com/malarky42/stash-yuris-ch-analyzer/main/index.yml

2. Install **Yuri's CH Analyzer** from the new source. Reload plugins and refresh the browser.
3. In **Settings → Plugins → Yuri's CH Analyzer**, select **Check dependencies**. Review any proposed installation steps before confirming.

**Upgrading from 1.2.0 or earlier** — Stash treats `yuri_ch_analyzer` as a separate plugin. Back up any modified presets, install the new ID, then disable the old `ch_audio` entry before generating scripts. Refresh the browser. Existing media and scripts require no migration. The new plugin reuses a compatible `ch-audio-deps` folder when present.

For a manual install, extract [the plugin ZIP](packages/yuri_ch_analyzer-1.6.0.zip) **inside a folder named yuri_ch_analyzer** under your Stash plugins directory. The descriptor belongs at `yuri_ch_analyzer/yuri_ch_analyzer.yml`. For Docker, use a persistent plugins mount.

## Requirements

Use **Settings → Plugins → Reload Plugins**, refresh the browser, then find **Yuri's CH Analyzer** under **Plugins**. Select **Check dependencies**. The plugin needs a working python3 interpreter to start the check. Use Python 3.11 or newer.

The check reports the plugin process UID, installed library versions, FFmpeg availability, private storage permissions, pip and system package access. It does not install anything. Package access is estimated from the process identity, available commands and filesystem permissions. The check does not test repository connectivity or access to individual scene folders.

When setup is possible, review the proposed steps and press **Install dependencies** to confirm. Stash queues the work and checks again afterward. With pip, prebuilt NumPy and SciPy packages are stored in the Stash configuration directory under `yuri-ch-analyzer-deps`, separated by Python version and platform. Persist that directory across container replacements. On Alpine without pip the installer can use apk. On Debian it can add pip with apt-get. Missing FFmpeg requires system package access. System packages need a writable container with root access and may be lost on recreation. Scene generation never installs packages.

The Stash process needs NumPy 2 and SciPy 1.16 or newer, FFmpeg on PATH, a writable media folder and writable temporary storage. Budget about 346 MB of temporary disk per hour of video for Audio v1 or 461 MB for Audio v2 and v3. The renderer, detector and six profiles are bundled. No CH Player installation, API key or separate service is needed.

## Manual fallback

Check inside the Stash runtime with these commands.

    python3 -c "import numpy, scipy; print(numpy.__version__, scipy.__version__)"
    ffmpeg -version

For a dedicated virtual environment, install the dependencies there and change the first exec entry in yuri_ch_analyzer.yml from python3 to the absolute path to that environment's Python executable. Keep the environment outside the plugin folder.

    python3 -m venv /opt/ch-audio
    /opt/ch-audio/bin/python -m pip install "numpy>=2,<3" "scipy>=1.16,<2"

Use a Python version supported by the installed dependencies. For a container, include the dependencies in the image so they survive recreation. In Stash, use **Settings → Plugins → Reload Plugins**, then refresh the scene page.

## Generate

Open the three-dot **Operations** menu in the scene’s left pane and select **Audio funscript…**. Choose an analyzer, motion profile and speed limit, then press **Generate**. The browser remembers the last submitted choices. The defaults are Audio v1, Favorite 1 - Simplified and 800 mm/s (708 points/s at CH Player's 112.993 mm travel).

- **Audio v1 · Recurring click** uses the original detector. Try this first for a consistent click across songs.
- **Audio v2 · Bass kick (experimental)** adapts CH Scripting's Audio Analysis v1 for a repeated bass kick. It combines three frequency bands, checks matches against the local background and recovers obscured pairs only when their timing holds across four window sizes. It can mistake musical drums for cues. Verify representative sections before relying on it.
- **Audio v3 · Unified waveform (experimental)** searches 16 overlapping frequency ranges for recurring sounds, including short clicks, kicks and chirps. It learns a waveform from aligned examples across the scene, then scans from the beginning with a filter that discounts loud background frequencies. Weak matches need corroborating evidence. Spectral hints for a dual-peak click and a 1 kHz tone can boost a recurring candidate. No stock recordings or previous scripts are needed. The analysis sidecar records ranked frequency ranges, match counts by section and any spectral hint. The scores are relative rankings within one scene.

V3 revision 2 also rechecks weak peaks for sustained sounds. It requires a nearby strong detection, enough space on each side and consistent timing across five measurements. This step never estimates a missing time from tempo. The sidecar lists additional hits in `diagnostics.recovered_ms` and earlier V3 caches are refreshed on the next generation.

All three engines use FFmpeg and run locally without visual analysis. V3 follows one primary sound throughout a scene. A changing cue or a repeated music sample can lead to misses or extra hits. Try V1 or V2 for comparison. After updating, refresh the scene page and choose V3 in the Analyzer dropdown. Existing preferences and earlier sidecars remain separate.

Keep the scene page open to see the result. Stash runs the task in its queue even if you navigate away. The latest result per scene is saved under yuri-ch-analyzer-results in the Stash configuration folder. A completed job can report a no-click result in the scene UI. After saving, the plugin adds **Scripted by Yuri** to the scene, creating the tag if needed. Existing tags are preserved. If tagging fails, the plugin shows a warning and still queues the folder rescan. A follow-up checks the scan completed successfully and requests only interactive heatmaps and speeds for the selected scene. Refresh the scene after the Generate job finishes.

New scripts use `metadata.creator` set to “Yuri's CH Analyzer” and include “Created with AI Assistance” in `metadata.tags`. The funscript also records the engine, revision, profile and speed in `metadata.yuri_ch_analyzer`.

For movie.mp4, the new file is movie.funscript. Its predecessor becomes movie.old.funscript. Any older backup is preserved as movie.old.2.funscript, then .3 and so on. File contents are preserved even on shares without hard links. Use a single regular media file per scene with its normal same-name sidecar. A script reported by Stash but absent from that location blocks generation. Avoid concurrent edits while generating.

Both analyzers require at least 48 seconds of material. Neither uses an existing script or visual timing. If no recurring audio click is found, existing files stay untouched. Repeated music samples can still resemble a click. Review generated scripts before use.

## Saved analysis

After saving a script, the plugin writes a compact JSON file beside the video, for example movie.yuri.audio_v1.json. Each engine keeps its own timestamps in milliseconds, summary diagnostics, source size, modification time, engine revision and checksum. The sidecar contains no media or file paths. Changing the speed or profile reuses the timeline. Delete the sidecar to force a fresh analysis. Missing, outdated or damaged files trigger a fresh scan. A sidecar write failure leaves the generated script usable.

## Quiet previews (experimental)

Audio v3 can mark softer bass phrases in a gap before a louder regular passage. It looks for repeated groups of three or a steady run that continues into the next passage. It cannot read an on-screen rest instruction or determine creator intent.

The default is 25% travel, which shortens preview strokes around the midpoint. Choose Off to omit marked beats or Full travel to use the normal profile. The picker remembers your choice. Off still allows the profile's normal return motion between surrounding beats. Changing the selection reuses the same analysis. The v3 sidecar records the groups in `diagnostics.quiet_previews_ms`.

## Speed limits

Edit [speed_limits.json](yuri_ch_analyzer/speed_limits.json) to change the available speeds and default. Use unique integers from 1 to 800 mm/s. The default must be in the list. Explicit speed choices override legacy profile speeds. Back up custom settings before updating the plugin.

## Profiles

Each JSON file in [profiles](yuri_ch_analyzer/profiles) defines one menu choice. Copy a file in the installed plugin’s `profiles/` directory, give it a new filename and reopen **Audio funscript…**. The filename without `.json` is the label. Remove the file to remove the choice. Keep a separate copy of customizations before updating the plugin.

For example, save this as `Narrow range.json` to add an Adaptive profile with a reduced range.

```json
{
  "order": 15,
  "generation": {"strategy": "Adaptive", "low": 10, "high": 90, "rest": 50}
}
```

The lowest order is selected first. A missing order sorts at 1000, with ties sorted by filename. The [renderer](yuri_ch_analyzer/renderer.py) validates generation parameters and supplies omitted defaults. Strategies are Adaptive, Alternate, Cycle and Faithful. Faithful accepts only the strategy field. Invalid profiles are skipped with a warning. The server loads the selected profile again before analysis.

## Community plugin compatibility

The dependency check and explicit installation remain in Settings. Stash [resolves plugin requirements within one index](https://docs.stashapp.cc/in-app-manual/plugins/), so installing this standalone source should not depend on another index.

- [CommunityScriptsUILibrary](https://github.com/stashapp/CommunityScripts/tree/main/plugins/CommunityScriptsUILibrary) offers browser helpers for GraphQL and UI elements. It cannot manage server packages.
- [PythonDepManager](https://github.com/stashapp/CommunityScripts/tree/main/plugins/PythonDepManager) isolates Python packages, checks for Git and pip, and can install during import. The analyzer keeps setup explicit, checks for FFmpeg and can run without Git.
- [Python Tools Installer](https://github.com/stashapp/CommunityScripts/tree/main/plugins/PythonToolsInstaller) targets stashapp-tools. This plugin already uses the Stash session directly and needs NumPy and SciPy instead.

## Development

Run the following in a Python 3.11+ virtual environment with Node.js available for the JavaScript syntax checks.

    python -m pip install "numpy>=2,<3" "scipy>=1.16,<2" pytest
    python -m pytest -q
    node --check yuri_ch_analyzer/scene.js
    node --check yuri_ch_analyzer/settings.js
    python build.py

The tests use synthetic input and temporary files. The build packages only the files listed in build.py. For a new release, update the descriptor version, index date in build.py and manual download link. Rebuild and commit the ZIP with index.yml. CI checks that the committed package and SHA-256 digest match the source.
