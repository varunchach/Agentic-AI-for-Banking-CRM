const state = {
  sessionId: null,
  customersCache: [],
  health: null,
};

const el = (id) => document.getElementById(id);

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;");
}

function renderMarkdownLite(md) {
  const safe = escapeHtml(md || "");
  const lines = safe.split("\n");
  let html = "";
  let inList = false;

  for (const rawLine of lines) {
    const line = rawLine.trim();
    if (line.startsWith("### ")) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<h4>${formatInline(line.slice(4))}</h4>`;
    } else if (line.startsWith("## ")) {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<h3>${formatInline(line.slice(3))}</h3>`;
    } else if (line.startsWith("- ") || line.startsWith("* ")) {
      if (!inList) { html += "<ul>"; inList = true; }
      html += `<li>${formatInline(line.slice(2))}</li>`;
    } else if (!line) {
      if (inList) { html += "</ul>"; inList = false; }
    } else {
      if (inList) { html += "</ul>"; inList = false; }
      html += `<p>${formatInline(line)}</p>`;
    }
  }
  if (inList) html += "</ul>";
  return html;
}

function formatInline(text) {
  return text
    .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>")
    .replace(/`(.+?)`/g, "<code>$1</code>");
}

function formatInr(amount) {
  if (amount == null) return "N/A";
  return "₹" + Number(amount).toLocaleString("en-IN");
}

async function fetchHealth() {
  const res = await fetch("/api/health");
  const data = await res.json();
  state.health = data;

  const pillDb = el("pillDb");
  pillDb.textContent = `CRM DB: ${data.customers_count} Customers | ${data.transactions_count} Txns`;
  pillDb.className = "pill pill-ok";

  const auc = data.ml_model_metrics?.roc_auc ?? "N/A";
  const pillMl = el("pillMl");
  pillMl.textContent = `ML Propensity ROC-AUC: ${auc}`;
  pillMl.className = "pill pill-ok";

  const pillOpenAi = el("pillOpenAi");
  if (data.openai_configured) {
    pillOpenAi.textContent = `OpenAI: ${data.openai_model} Ready`;
    pillOpenAi.className = "pill pill-ok";
    el("configWarningBanner").classList.add("hidden");
  } else {
    pillOpenAi.textContent = "OpenAI: Key Placeholder in .env";
    pillOpenAi.className = "pill pill-warn";
    el("configWarningBanner").classList.remove("hidden");
  }

  const pillLs = el("pillLangSmith");
  if (data.langsmith_enabled) {
    pillLs.textContent = `LangSmith: ${data.langsmith_project}`;
    pillLs.className = "pill pill-ok";
  } else {
    pillLs.textContent = "LangSmith: Off";
    pillLs.className = "pill pill-neutral";
  }

  const pillHs = el("pillHubSpot");
  if (data.hubspot_configured) {
    pillHs.textContent = "HubSpot: Token Configured";
    pillHs.className = "pill pill-ok";
  } else {
    pillHs.textContent = "HubSpot: Add Token in .env";
    pillHs.className = "pill pill-warn";
  }
}

async function loadDemoPrompts() {
  const res = await fetch("/api/demo-prompts");
  const data = await res.json();
  const container = el("demoPromptsList");
  container.innerHTML = "";
  for (const item of data.prompts) {
    const btn = document.createElement("button");
    btn.className = "demo-btn";
    btn.innerHTML = `
      <span class="demo-tag">${escapeHtml(item.tag)}</span>
      <span class="demo-title">${escapeHtml(item.label)}</span>
    `;
    btn.addEventListener("click", () => {
      el("chatInput").value = item.prompt;
      el("chatInput").focus();
    });
    container.appendChild(btn);
  }
}

async function loadSessions() {
  const res = await fetch("/api/sessions");
  const data = await res.json();
  const list = el("sessionsList");
  list.innerHTML = "";

  if (!data.sessions.length) {
    list.innerHTML = `<p class="muted" style="font-size:12px;">No saved conversations yet.</p>`;
    return;
  }

  for (const s of data.sessions) {
    const row = document.createElement("div");
    row.className = `session-item ${s.session_id === state.sessionId ? "active" : ""}`;
    row.innerHTML = `
      <span class="session-title" title="${escapeHtml(s.title)}">${escapeHtml(s.title)}</span>
      <button class="session-del" title="Delete session">&times;</button>
    `;
    row.addEventListener("click", (e) => {
      if (e.target.classList.contains("session-del")) {
        e.stopPropagation();
        deleteSession(s.session_id);
      } else {
        openSession(s.session_id);
      }
    });
    list.appendChild(row);
  }
}

async function openSession(sessionId) {
  const res = await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`);
  if (!res.ok) return;
  const data = await res.json();
  state.sessionId = data.session_id;

  const container = el("chatMessages");
  container.innerHTML = "";
  let latestTrace = [];
  for (const turn of data.turns) {
    appendUserMessage(turn.user_message);
    appendAssistantResponse(turn.response);
    latestTrace = turn.response.trace || [];
  }
  renderTrace(latestTrace);
  loadSessions();
}

async function deleteSession(sessionId) {
  await fetch(`/api/sessions/${encodeURIComponent(sessionId)}`, { method: "DELETE" });
  if (state.sessionId === sessionId) {
    startNewSession();
  } else {
    loadSessions();
  }
}

function startNewSession() {
  state.sessionId = null;
  const container = el("chatMessages");
  container.innerHTML = "";
  const welcome = document.createElement("div");
  welcome.className = "welcome-card";
  welcome.innerHTML = `
    <h2>New Relationship Manager Session</h2>
    <p>Select a Demo Use Case on the left or type a natural-language request below.</p>
  `;
  container.appendChild(welcome);
  renderTrace([]);
  loadSessions();
}

function appendUserMessage(text) {
  const welcome = el("welcomeCard");
  if (welcome) welcome.remove();

  const div = document.createElement("div");
  div.className = "msg-user";
  div.textContent = text;
  el("chatMessages").appendChild(div);
  el("chatMessages").scrollTop = el("chatMessages").scrollHeight;
}

function appendAssistantResponse(resp) {
  const card = document.createElement("div");
  card.className = "msg-assistant";

  // 1. Execution Plan
  if (resp.execution_plan) {
    const plan = resp.execution_plan;
    const stepsHtml = (plan.steps || []).map((s) => `<li>${escapeHtml(s)}</li>`).join("");
    card.innerHTML += `
      <details class="plan-box" open>
        <summary>Task Plan: ${escapeHtml(plan.intent)} (${escapeHtml(plan.target_product)} | Tone: ${escapeHtml(plan.tone)})</summary>
        <ol class="plan-steps">${stepsHtml}</ol>
      </details>
    `;
  }

  // 2. Summary Markdown
  card.innerHTML += `<div class="reply-markdown">${renderMarkdownLite(resp.reply_markdown)}</div>`;

  // 3. Lead Scorecards
  if (resp.leads && resp.leads.length) {
    const leadsHtml = resp.leads
      .map((lead) => {
        const drivers = (lead.top_drivers || []).map((d) => `<li>${escapeHtml(d)}</li>`).join("");
        const consentText = lead.dnd_registered
          ? "DND Registered"
          : lead.whatsapp_opt_in
          ? "WhatsApp Opt-In"
          : "No WhatsApp Opt-In";
        return `
          <div class="lead-card">
            <div class="lead-top">
              <div>
                <div class="lead-name">${escapeHtml(lead.full_name)}</div>
                <div class="lead-meta">${escapeHtml(lead.customer_id)} ${lead.city ? "• " + escapeHtml(lead.city) : ""} • ${consentText}</div>
              </div>
              <span class="tier-badge tier-${escapeHtml(lead.value_tier)}">${escapeHtml(lead.value_tier)} (${lead.value_score})</span>
            </div>
            <div class="prob-row">
              <span>Conversion Likelihood (${escapeHtml(lead.conversion_band)})</span>
              <span>${lead.conversion_probability_pct}%</span>
            </div>
            <div class="prob-bar-bg">
              <div class="prob-bar-fill" style="width:${Math.min(100, Math.max(0, lead.conversion_probability_pct))}%"></div>
            </div>
            <ul class="drivers-list">${drivers}</ul>
            <div class="offer-pill">
              <strong>${escapeHtml(lead.recommended_product)}:</strong> ${escapeHtml(lead.offer_summary)}
            </div>
            <button type="button" class="push-crm-btn" data-push-cid="${escapeHtml(lead.customer_id)}">
              Push Deal &amp; Note to HubSpot
            </button>
            <div class="push-crm-result hidden" data-push-status="${escapeHtml(lead.customer_id)}"></div>
          </div>
        `;
      })
      .join("");
    card.innerHTML += `
      <div>
        <div class="section-label">Identified High-Potential Leads (${resp.leads.length})</div>
        <div class="leads-grid">${leadsHtml}</div>
      </div>
    `;

    card.querySelectorAll(".push-crm-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const cid = btn.getAttribute("data-push-cid");
        const leadObj = (resp.leads || []).find((l) => l.customer_id === cid);
        const msgObj = (resp.outreach_messages || []).find((m) => m.customer_id === cid);
        const statusEl = card.querySelector(`[data-push-status="${cid}"]`);
        pushLeadToHubSpot(btn, statusEl, leadObj, msgObj);
      });
    });
  }

  // 4. WhatsApp Outreach & Compliance Guardrails
  if (resp.outreach_messages && resp.outreach_messages.length) {
    const cardsHtml = resp.outreach_messages
      .map((msg, idx) => {
        const status = msg.compliance_status || "PASS";
        const violations = (msg.compliance_violations || [])
          .map((v) => `<li>${escapeHtml(v)}</li>`)
          .join("");

        let bodyHtml = "";
        if (status === "BLOCKED") {
          bodyHtml = `
            <div class="blocked-box">
              <strong>Outreach Suppressed by Compliance Guardrail</strong>
              ${violations ? `<ul style="margin:6px 0 0;padding-left:16px;">${violations}</ul>` : ""}
              ${msg.recommended_action ? `<p style="margin:6px 0 0;"><strong>Action:</strong> ${escapeHtml(msg.recommended_action)}</p>` : ""}
            </div>
          `;
        } else {
          bodyHtml = `
            <div class="wa-bubble">${escapeHtml(msg.message_text)}</div>
            ${violations ? `<div style="font-size:12px;color:#945200;"><ul>${violations}</ul></div>` : ""}
            <button type="button" class="copy-btn" data-copy-idx="${idx}">Copy WhatsApp Text</button>
          `;
        }

        return `
          <div class="outreach-card">
            <div class="outreach-header">
              <strong>${escapeHtml(msg.customer_name)} (${escapeHtml(msg.customer_id)})</strong>
              <span class="tier-badge badge-${escapeHtml(status)}">${escapeHtml(status)}</span>
            </div>
            ${bodyHtml}
          </div>
        `;
      })
      .join("");

    card.innerHTML += `
      <div>
        <div class="section-label">Personalized WhatsApp Outreach &amp; Compliance Checks</div>
        <div class="outreach-grid">${cardsHtml}</div>
      </div>
    `;

    card.querySelectorAll(".copy-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const idx = Number(btn.getAttribute("data-copy-idx"));
        const text = resp.outreach_messages[idx]?.message_text || "";
        navigator.clipboard?.writeText(text);
        btn.textContent = "Copied!";
        setTimeout(() => { btn.textContent = "Copy WhatsApp Text"; }, 1500);
      });
    });
  }

  el("chatMessages").appendChild(card);
  el("chatMessages").scrollTop = el("chatMessages").scrollHeight;
}

function renderTrace(traceEvents) {
  const list = el("traceList");
  const summary = el("traceSummary");
  if (!traceEvents || !traceEvents.length) {
    summary.textContent = "Awaiting query";
    list.innerHTML = `<div class="trace-empty">Run a query to inspect Planner decomposition, tool inputs/outputs, and execution latency.</div>`;
    return;
  }

  const totalMs = traceEvents.reduce((acc, ev) => acc + (ev.duration_ms || 0), 0);
  const toolCount = traceEvents.filter((e) => e.node === "tool").length;
  summary.textContent = `${toolCount} tool calls • ${(totalMs / 1000).toFixed(2)}s`;

  list.innerHTML = traceEvents
    .map(
      (ev) => `
      <div class="trace-item">
        <div class="trace-item-head">
          <span class="node-tag node-${escapeHtml(ev.node)}">${escapeHtml(ev.node)}</span>
          <span style="color:#5b6b82;">${ev.duration_ms} ms</span>
        </div>
        <div style="font-weight:600;color:#0f1e36;">#${ev.step_index} ${escapeHtml(ev.name)}</div>
        <div class="trace-io"><strong>In:</strong> ${escapeHtml(ev.input_summary)}</div>
        <div class="trace-io"><strong>Out:</strong> ${escapeHtml(ev.output_summary)}</div>
      </div>
    `
    )
    .join("");
}

async function handleSend(event) {
  event.preventDefault();
  const input = el("chatInput");
  const message = input.value.trim();
  if (!message) return;

  input.value = "";
  appendUserMessage(message);

  const loading = document.createElement("div");
  loading.className = "loading-bubble";
  loading.textContent = "Agent running: decomposing plan, querying SQLite CRM, scoring ML propensity & checking compliance...";
  el("chatMessages").appendChild(loading);
  el("chatMessages").scrollTop = el("chatMessages").scrollHeight;

  el("sendBtn").disabled = true;
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: state.sessionId, message }),
    });
    const data = await res.json();
    loading.remove();

    if (!res.ok) {
      const errBox = document.createElement("div");
      errBox.className = "msg-assistant";
      errBox.innerHTML = `<div class="blocked-box"><strong>Notice (${res.status}):</strong> ${escapeHtml(data.detail || "Request failed")}</div>`;
      el("chatMessages").appendChild(errBox);
      return;
    }

    state.sessionId = data.session_id;
    appendAssistantResponse(data);
    renderTrace(data.trace || []);
    loadSessions();
  } catch (err) {
    loading.remove();
    const errBox = document.createElement("div");
    errBox.className = "msg-assistant";
    errBox.innerHTML = `<div class="blocked-box">Network error: ${escapeHtml(err.message)}</div>`;
    el("chatMessages").appendChild(errBox);
  } finally {
    el("sendBtn").disabled = false;
  }
}

/* CRM Database Explorer */
async function openExplorer() {
  el("explorerDrawer").classList.remove("hidden");
  if (!state.customersCache.length) {
    const res = await fetch("/api/customers?limit=75");
    const data = await res.json();
    state.customersCache = data.customers || [];
  }
  renderCustomerTable();
}

function renderCustomerTable() {
  const query = el("customerSearchInput").value.trim().toLowerCase();
  const tier = el("tierFilterSelect").value;
  const tbody = el("customerTableBody");

  const filtered = state.customersCache.filter((c) => {
    if (tier && c.value_tier !== tier) return false;
    if (query) {
      const hay = `${c.customer_id} ${c.full_name} ${c.city} ${c.occupation}`.toLowerCase();
      if (!hay.includes(query)) return false;
    }
    return true;
  });

  tbody.innerHTML = filtered
    .map((c) => {
      const consent = c.dnd_registered ? "DND" : c.whatsapp_opt_in ? "Opt-In" : "No";
      return `
        <tr data-cid="${escapeHtml(c.customer_id)}">
          <td>${escapeHtml(c.customer_id)}</td>
          <td><strong>${escapeHtml(c.full_name)}</strong></td>
          <td>${escapeHtml(c.city)}</td>
          <td><span class="tier-badge tier-${escapeHtml(c.value_tier)}">${escapeHtml(c.value_tier)}</span></td>
          <td>${formatInr(c.monthly_income)}</td>
          <td>${formatInr(c.avg_monthly_balance)}</td>
          <td>${c.credit_score}</td>
          <td>${consent}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr").forEach((tr) => {
    tr.addEventListener("click", () => loadCustomerDetail(tr.getAttribute("data-cid")));
  });
}

async function loadCustomerDetail(cid) {
  const card = el("customerDetailCard");
  card.innerHTML = "Loading Customer 360...";
  const res = await fetch(`/api/customers/${encodeURIComponent(cid)}`);
  const d = await res.json();
  const c = d.customer;
  const a = d.analytics;
  const notes = (d.notes || [])
    .map((n) => `<li><strong>${escapeHtml(n.note_date)} (${escapeHtml(n.life_event_tag)}):</strong> ${escapeHtml(n.summary)}</li>`)
    .join("");
  const txs = (d.recent_transactions || [])
    .slice(0, 6)
    .map((t) => `<li>${escapeHtml(t.tx_date)} • ${escapeHtml(t.category)} • ${formatInr(t.amount)} (${escapeHtml(t.tx_type)})</li>`)
    .join("");

  card.innerHTML = `
    <h3 style="margin-top:0;">${escapeHtml(c.full_name)} (${escapeHtml(c.customer_id)})</h3>
    <p>${escapeHtml(c.occupation)} • ${escapeHtml(c.city)} • ${escapeHtml(c.employer_tier)}</p>
    <p><strong>Value Tier:</strong> ${escapeHtml(d.value_assessment.tier)} (${d.value_assessment.value_score}) | <strong>AUM:</strong> ${formatInr(c.aum)}</p>
    <p><strong>DTI Ratio:</strong> ${(a.dti_ratio * 100).toFixed(1)}% | <strong>90d Big-Ticket Spend:</strong> ${formatInr(a.big_ticket_spend_90d)}</p>
    <p><strong>Products:</strong> ${escapeHtml((c.existing_products || []).join(", "))}</p>
    <h4>RM Interaction Notes</h4>
    <ul>${notes}</ul>
    <h4>Recent Transactions</h4>
    <ul>${txs}</ul>
  `;
}

function showCrmNote(text, isError = false) {
  const note = el("crmStatusNote");
  note.textContent = text;
  note.className = isError ? "crm-status-note crm-err" : "crm-status-note";
}

function parseOfferAmount(offerText) {
  const match = String(offerText || "").replace(/,/g, "").match(/(\d{5,8})/);
  return match ? Number(match[1]) : null;
}

async function syncFromHubSpot() {
  const btn = el("syncHubSpotBtn");
  btn.disabled = true;
  showCrmNote("Syncing Contacts & Notes from HubSpot...");
  try {
    const res = await fetch("/api/crm/sync", { method: "POST" });
    const data = await res.json();
    if (!res.ok) {
      showCrmNote(data.detail || "HubSpot sync failed.", true);
      return;
    }
    showCrmNote(
      `Synced ${data.fetched_contacts} contacts (+${data.imported_contacts} new, ${data.updated_contacts} updated) & ${data.imported_notes} notes.`
    );
    state.customersCache = [];
    fetchHealth();
  } catch (err) {
    showCrmNote(`Network error: ${err.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

async function seedHubSpot() {
  const btn = el("seedHubSpotBtn");
  btn.disabled = true;
  showCrmNote("Seeding 8 anchor personas to HubSpot...");
  try {
    const res = await fetch("/api/crm/seed-hubspot", { method: "POST" });
    const data = await res.json();
    if (!res.ok) {
      showCrmNote(data.detail || "HubSpot seeding failed.", true);
      return;
    }
    showCrmNote(`Seeded ${data.seeded_count} banking personas & RM notes to HubSpot.`);
  } catch (err) {
    showCrmNote(`Network error: ${err.message}`, true);
  } finally {
    btn.disabled = false;
  }
}

async function pushLeadToHubSpot(btn, statusEl, lead, msg) {
  if (!lead) return;
  btn.disabled = true;
  btn.textContent = "Pushing to HubSpot...";
  try {
    const res = await fetch("/api/crm/push-lead", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        customer_id: lead.customer_id,
        recommended_product: lead.recommended_product,
        offer_amount: parseOfferAmount(lead.offer_summary),
        conversion_probability_pct: lead.conversion_probability_pct,
        top_drivers: lead.top_drivers || [],
        outreach_message: msg?.message_text || "",
        compliance_status: msg?.compliance_status || "PASS",
        compliance_notes: (msg?.compliance_violations || []).join("; "),
      }),
    });
    const data = await res.json();
    statusEl.classList.remove("hidden");
    if (!res.ok) {
      statusEl.className = "push-crm-result err";
      statusEl.textContent = data.detail || "Push failed.";
      btn.textContent = "Retry Push to HubSpot";
      btn.disabled = false;
      return;
    }
    statusEl.className = "push-crm-result";
    statusEl.textContent = `Logged to HubSpot! Deal #${data.deal_id} • Note #${data.note_id}`;
    btn.textContent = "Synced to HubSpot";
  } catch (err) {
    statusEl.classList.remove("hidden");
    statusEl.className = "push-crm-result err";
    statusEl.textContent = `Network error: ${err.message}`;
    btn.textContent = "Retry Push to HubSpot";
    btn.disabled = false;
  }
}

document.addEventListener("DOMContentLoaded", () => {
  fetchHealth();
  loadDemoPrompts();
  loadSessions();

  el("chatForm").addEventListener("submit", handleSend);
  el("chatInput").addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend(e);
    }
  });
  el("newSessionBtn").addEventListener("click", startNewSession);
  el("openExplorerBtn").addEventListener("click", openExplorer);
  el("syncHubSpotBtn").addEventListener("click", syncFromHubSpot);
  el("seedHubSpotBtn").addEventListener("click", seedHubSpot);
  el("closeExplorerBtn").addEventListener("click", () => el("explorerDrawer").classList.add("hidden"));
  el("customerSearchInput").addEventListener("input", renderCustomerTable);
  el("tierFilterSelect").addEventListener("change", renderCustomerTable);
});
