(() => {
  "use strict";
  const operation = 'mutation($args: Map) { runPluginOperation(plugin_id: "yuri_ch_analyzer", args: $args) }';
  const task = 'mutation($args: Map) { runPluginTask(plugin_id: "yuri_ch_analyzer", task_name: "Generate audio funscript", args_map: $args) }';
  const job = "query($id: ID!) { findJob(input: {id: $id}) { status error } }";
  let current;

  function mount(scene, endpoint) {
    const scope = new AbortController();
    const root = document.createElement("dialog");
    root.className = "bg-dark text-white rounded border-secondary p-4";
    root.style.cssText = "width:min(440px,94vw);border-width:1px;box-shadow:0 12px 45px #0009";
    root.setAttribute("aria-label", "Audio funscript");
    const heading = document.createElement("h4");
    heading.textContent = "Audio funscript";
    const close = document.createElement("button");
    close.type = "button";
    close.className = "btn btn-secondary btn-sm";
    close.textContent = "Close";
    close.onclick = () => root.close();
    const form = document.createElement("form");
    form.className = "mt-3";
    const preferenceKey = "yuri_ch_analyzer.preferences";
    function picker(title) {
      const label = document.createElement("label");
      label.textContent = title;
      const input = document.createElement("select");
      input.className = "form-control form-control-sm";
      label.className = "w-100 mb-3";
      label.append(input);
      form.append(label);
      return input;
    }
    const analyzer = picker("Analyzer");
    const select = picker("Motion profile");
    const speed = picker("Speed limit");
    const preview = picker("Quiet preview strokes (experimental)");
    const inputs = [analyzer, select, speed, preview];
    function showPreview() {
      preview.parentElement.hidden = analyzer.value !== "audio_v3";
    }
    analyzer.onchange = showPreview;
    showPreview();
    const submit = document.createElement("button");
    submit.type = "submit";
    submit.className = "btn btn-primary btn-sm ml-2";
    submit.textContent = "Generate";
    submit.disabled = true;
    const note = document.createElement("div");
    note.textContent = "An existing script will become .old.funscript. Older backups are numbered.";
    const status = document.createElement("div");
    status.setAttribute("role", "status");
    note.className = "small mb-3";
    const controls = document.createElement("div");
    controls.className = "d-flex justify-content-end";
    controls.append(close, submit);
    form.append(note, controls);
    root.append(heading, form, status);
    document.body.append(root);

    async function call(query, variables) {
      const response = await fetch(endpoint, {
        method: "POST", credentials: "same-origin", signal: scope.signal,
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({query, variables})
      });
      const body = await response.json();
      if (!response.ok || body.errors?.length)
        throw Error(body.errors?.[0]?.message || "Stash request failed.");
      return body.data;
    }
    async function invoke(args) {
      const raw = (await call(operation, {args})).runPluginOperation;
      if (raw?.error) throw Error(raw.error);
      return raw?.output ?? raw;
    }
    function show(message, error = false) {
      status.className = error ? "text-danger" : "mt-1";
      status.textContent = message;
    }
    let loading = false;
    async function open() {
      if (!root.open) root.showModal();
      if (loading || select.disabled) return;
      let saved = {};
      try { saved = JSON.parse(localStorage.getItem(preferenceKey)) || {}; } catch {}

      submit.disabled = true;
      inputs.forEach(input => input.replaceChildren());
      loading = true;
      show("Loading options…");
      try {
        const {profiles, engines, speeds, default_speed, warnings} = await invoke({operation: "profiles"});
        for (const [id, title] of Object.entries(engines)) analyzer.add(new Option(title, id));
        for (const name of profiles) select.add(new Option(name, name));
        for (const limit of speeds) speed.add(new Option(limit + " mm/s", String(limit)));
        if (!profiles.length) throw Error(["No valid profiles found.", ...warnings].join(" "));
        if (Object.hasOwn(engines, saved.engine)) analyzer.value = saved.engine;
        preview.add(new Option("Off", "0"));
        preview.add(new Option("25% travel", "25"));
        preview.add(new Option("Full travel", "100"));
        preview.value = [0, 25, 100].includes(saved.quiet_preview_percent)
          ? String(saved.quiet_preview_percent) : "25";
        showPreview();
        if (profiles.includes(saved.profile)) select.value = saved.profile;
        speed.value = String(speeds.includes(saved.speed_mm_s) ? saved.speed_mm_s : default_speed);
        submit.disabled = false;
        show(warnings.join(" "), warnings.length > 0);
        select.focus();
      } catch (e) { show(e.message, true); }
      finally { loading = false; }
    }
    async function waitFor(id) {
      while (!scope.signal.aborted) {
        await new Promise(resolve => setTimeout(resolve, 1000));
        const {findJob: state} = await call(job, {id});
        if (!state || ["CANCELLED", "FINISHED", "FAILED"].includes(state.status)) return state;
      }
    }
    form.onsubmit = async event => {
      event.preventDefault();
      if (submit.disabled) return;
      const choices = {engine: analyzer.value, profile: select.value, speed_mm_s: Number(speed.value),
        quiet_preview_percent: Number(preview.value)};
      try { localStorage.setItem(preferenceKey, JSON.stringify(choices)); } catch {}
      inputs.forEach(input => { input.disabled = true; });
      submit.disabled = true;
      const token = Array.from(crypto.getRandomValues(new Uint8Array(16)),
        n => n.toString(16).padStart(2, "0")).join("");
      const args = {scene_id: scene, token};
      show("Queuing analysis…");
      try {
        const {runPluginTask: id} = await call(task, {
          args: {...args, operation: "generate", ...choices}
        });
        show("Analyzing scene audio…");
        const state = await waitFor(id);
        if (state?.status === "CANCELLED") return show("Task cancelled. Check the scene before retrying.");
        let result = await invoke({...args, operation: "result"});
        if (result.follow) {
          show(result.message + " Waiting for rescan…");
          await waitFor(result.follow);
          result = await invoke({...args, operation: "result"});
          if (result.follow) return show(result.message + " Refresh did not complete. Check Stash tasks.", true);
        }
        if (!result.ok) return show(result.message || state?.error || "Check the Stash task log.", true);
        show(result.message + " Generating heatmap and speeds…");
        const generated = await waitFor(result.heatmap);
        if (generated?.status !== "FINISHED" || generated.error)
          return show(result.message + " Heatmap generation did not complete. Check Stash tasks.", true);
        show(result.message + " Stash finished the heatmap and speeds job.");
      } catch (e) { show(e.message, true); }
      finally {
        inputs.forEach(input => { input.disabled = false; });
        submit.disabled = false;
      }
    };
    return {scene, open, close() { scope.abort(); root.remove(); }};
  }

  function refresh() {
    const match = location.pathname.match(/^(.*)\/scenes\/([1-9][0-9]{0,17})\/?$/);
    const prior = document.getElementById("yuri-ch-analyzer-action");
    if (prior && prior.dataset.scene !== match?.[2]) prior.remove();
    if (current && current.scene !== match?.[2]) {
      current.close();
      current = undefined;
    }
    if (!match) return;
    const menu = document.querySelector('.dropdown-menu.show[aria-labelledby="operation-menu"]');
    if (!menu || menu.querySelector("#yuri-ch-analyzer-action")) return;
    const item = document.createElement("button");
    item.id = "yuri-ch-analyzer-action";
    item.dataset.scene = match[2];
    item.type = "button";
    item.className = "bg-secondary text-white dropdown-item";
    item.textContent = "Audio funscript…";
    item.onclick = () => {
      if (location.pathname !== match[0]) return;
      menu.parentElement.querySelector('#operation-menu[aria-expanded="true"]')?.click();
      current ??= mount(match[2], match[1] + "/graphql");
      current.open();
    };
    menu.insertBefore(item, menu.querySelectorAll(".dropdown-item")[2] || null);
  }
  window.PluginApi?.Event?.addEventListener("stash:location", refresh);
  new MutationObserver(refresh).observe(document.body, {childList:true, subtree:true, attributes:true, attributeFilter:["aria-expanded"]});
  refresh();
})();
