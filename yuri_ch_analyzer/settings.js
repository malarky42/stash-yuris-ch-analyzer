(() => {
  const op = 'mutation($args: Map) { runPluginOperation(plugin_id: "yuri_ch_analyzer", args: $args) }';
  const task = 'mutation($args: Map) { runPluginTask(plugin_id: "yuri_ch_analyzer", task_name: "Install Yuri CH Analyzer dependencies", args_map: $args) }';
  const query = "query($id: ID!) { findJob(input: {id: $id}) { status error } }";

  function mount(host, endpoint) {
    const root = document.createElement("section");
    root.id = "yuri-ch-analyzer-dependencies";
    root.className = "my-2";
    root.setAttribute("aria-label", "Yuri CH Analyzer dependencies");
    const check = document.createElement("button");
    check.type = "button";
    check.className = "btn btn-secondary btn-sm";
    check.textContent = "Check dependencies";
    const install = document.createElement("button");
    install.type = "button";
    install.className = "btn btn-primary btn-sm ml-2";
    install.textContent = "Install dependencies";
    install.hidden = true;
    const status = document.createElement("div");
    status.setAttribute("role", "status");
    status.style.whiteSpace = "pre-line";
    status.className = "mt-2";
    root.append(check, install, status);
    host.append(root);
    let steps = [];

    async function call(query, variables) {
      const res = await fetch(endpoint, {
        method: "POST", credentials: "same-origin",
        headers: {"Content-Type": "application/json"},
        body: JSON.stringify({query, variables})
      });
      const body = await res.json();
      if (!res.ok || body.errors?.length) throw Error(body.errors?.[0]?.message || "Stash request failed.");
      return body.data;
    }

    async function invoke(args) {
      const raw = (await call(op, {args})).runPluginOperation;
      if (raw?.error) throw Error(raw.error);
      return raw?.output ?? raw;
    }

    async function inspect(message) {
      install.hidden = true;
      check.disabled = true;
      status.textContent = "Checking the Stash plugin environment…";
      try {
        const report = await invoke({operation:"check"});
        steps = report.steps;
        status.textContent = [message, report.ready ? "All dependencies available." : "Setup required.",
          report.facts.join(" · "), ...report.blockers, ...steps].filter(Boolean).join("\n");
        install.hidden = !steps.length;
      } catch (error) {
        status.textContent = "Check failed. Verify that Stash can run python3. " + error.message;
      } finally { check.disabled = false; }
    }

    check.onclick = () => inspect("");
    install.onclick = async () => {
      if (!steps.length || !window.confirm("Install these dependencies on the Stash server?\n\n" + steps.join("\n"))) return;
      const token = Array.from(crypto.getRandomValues(new Uint8Array(16)),
        n => n.toString(16).padStart(2, "0")).join("");
      install.hidden = true;
      check.disabled = true;
      status.textContent = "Installing dependencies through the Stash queue…";
      try {
        const {runPluginTask:id} = await call(task,{args:{operation:"install",confirmed:true,token}});
        while (root.isConnected) {
          await new Promise(resolve => setTimeout(resolve, 1500));
          const {findJob:state} = await call(query, {id});
          if (state?.status === "CANCELLED") { await inspect("Setup cancelled."); break; }
          if (!state || ["FAILED","FINISHED"].includes(state.status)) {
            const result = await invoke({operation:"install_result",token});
            await inspect(result.message || state?.error || "Check the Stash task log.");
            break;
          }
        }
      } catch (error) { status.textContent = error.message; }
      finally { check.disabled = false; }
    };
  }

  function refresh() {
    const route = location.pathname.match(/^(.*)\/settings\/?$/);
    if (!route || document.getElementById("yuri-ch-analyzer-dependencies")) return;
    const heading = [...document.querySelectorAll("h3")].find(h =>
      /^Yuri's CH Analyzer\s*\(/.test(h.textContent.trim()));
    if (heading) mount(heading.parentElement, route[1]+"/graphql");
  }
  window.PluginApi?.Event?.addEventListener("stash:location",refresh);
  setInterval(refresh,500);
  refresh();
})();
