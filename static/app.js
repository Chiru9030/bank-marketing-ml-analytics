(() => {
  const apiKeyInput = document.getElementById("apiKeyInput");
  const authBtn = document.getElementById("authBtn");
  const authStatus = document.getElementById("authStatus");
  const predictBtn = document.getElementById("predictBtn");
  const refreshLeadsBtn = document.getElementById("refreshLeadsBtn");
  const canvas = document.getElementById("rocCanvas");
  const ctx = canvas.getContext("2d");

  function setStatus(msg, cls) {
    authStatus.textContent = msg;
    authStatus.className = "status-text " + (cls || "");
  }

  async function apiFetch(url, options) {
    const res = await fetch(url, { credentials: "same-origin", ...options });
    const data = await res.json();
    if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
    return data;
  }

  function drawAnalyticsCanvas(metrics, jobRates) {
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0a1019";
    ctx.fillRect(0, 0, w, h);

    // Left half: ROC curve; Right half: Top Job Conversion Rates
    const pad = 34;
    const halfW = w * 0.46;
    const plotH = h - pad * 2;

    ctx.strokeStyle = "#334155";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad, h - pad);
    ctx.lineTo(halfW, pad);
    ctx.stroke();
    ctx.setLineDash([]);

    const pts = metrics.roc_curve || [];
    if (pts.length > 1) {
      ctx.strokeStyle = "#3b82f6";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      pts.forEach((pt, idx) => {
        const px = pad + pt.fpr * (halfW - pad);
        const py = h - pad - pt.tpr * plotH;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
    }
    ctx.fillStyle = "#e6edf3";
    ctx.font = "12px sans-serif";
    ctx.fillText(`ROC Curve (AUC = ${metrics.roc_auc})`, pad, 18);

    const barX = halfW + 34;
    const barMaxW = w - barX - 24;
    ctx.fillText("Conversion Rate by Job Cohort (%)", barX, 18);
    (jobRates || []).slice(0, 7).forEach((item, idx) => {
      const y = 38 + idx * 36;
      const bw = Math.min(1.0, item.subscribe_rate_pct / 85.0) * (barMaxW - 70);
      ctx.fillStyle = "#94a3b8";
      ctx.font = "11px sans-serif";
      ctx.fillText(item.job, barX, y + 12);
      ctx.fillStyle = item.subscribe_rate_pct >= 50 ? "#10b981" : "#3b82f6";
      ctx.fillRect(barX + 92, y + 2, Math.max(4, bw), 14);
      ctx.fillStyle = "#e6edf3";
      ctx.fillText(`${item.subscribe_rate_pct}%`, barX + 98 + Math.max(4, bw), y + 13);
    });
  }

  async function loadAnalyticsAndLeads() {
    try {
      const aData = await apiFetch("/api/analytics");
      const m = aData.metrics;
      document.getElementById("topAucBadge").textContent = String(m.roc_auc);
      document.getElementById("kpiAcc").textContent = `${(m.accuracy * 100).toFixed(2)}%`;
      document.getElementById("kpiPrec").textContent = `${(m.precision * 100).toFixed(2)}%`;
      document.getElementById("kpiRec").textContent = `${(m.recall * 100).toFixed(2)}%`;
      document.getElementById("kpiF1").textContent = `${(m.f1 * 100).toFixed(2)}%`;
      document.getElementById("kpiRows").textContent = String(m.total_rows);
      document.getElementById("rocSummaryLine").textContent =
        `Holdout n=${m.test_rows} | Confusion: TP=${m.confusion_matrix.tp}, FP=${m.confusion_matrix.fp}, TN=${m.confusion_matrix.tn}, FN=${m.confusion_matrix.fn}`;
      drawAnalyticsCanvas(m, aData.cohorts.job_rates);

      const lData = await apiFetch("/api/predictions");
      document.getElementById("scoredLeadsBadge").textContent = String(lData.lead_counts.total_scored);
      const tbody = document.getElementById("leadsTableBody");
      tbody.textContent = "";
      if (!lData.predictions.length) {
        const tr = document.createElement("tr");
        const td = document.createElement("td");
        td.colSpan = 9;
        td.className = "empty-cell";
        td.textContent = "No leads scored yet. Submit a profile above.";
        tr.appendChild(td);
        tbody.appendChild(tr);
        return;
      }

      lData.predictions.forEach((p) => {
        const tr = document.createElement("tr");
        const prof = p.profile || {};
        [
          p.prediction_id,
          `${prof.age} / ${prof.job}`,
          `$${prof.balance}`,
          `${prof.duration}s`,
          `${prof.contact} / ${prof.poutcome}`,
          `${(p.probability * 100).toFixed(1)}%`,
          p.propensity_tier,
          p.status,
        ].forEach((txt) => {
          const td = document.createElement("td");
          td.textContent = String(txt);
          tr.appendChild(td);
        });
        const actionTd = document.createElement("td");
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "btn mini safe-outline";
        btn.textContent = "Mark Converted";
        btn.addEventListener("click", async () => {
          await apiFetch(`/api/predictions/${encodeURIComponent(p.prediction_id)}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ status: "CONVERTED" }),
          });
          await loadAnalyticsAndLeads();
        });
        actionTd.appendChild(btn);
        tr.appendChild(actionTd);
        tbody.appendChild(tr);
      });
    } catch (err) {
      setStatus(err.message, "err");
    }
  }

  authBtn.addEventListener("click", async () => {
    try {
      await apiFetch("/api/session", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ api_key: apiKeyInput.value.trim() }),
      });
      setStatus("Authenticated", "ok");
      await loadAnalyticsAndLeads();
    } catch (err) {
      setStatus(err.message, "err");
    }
  });

  predictBtn.addEventListener("click", async () => {
    try {
      const payload = {
        age: Number(document.getElementById("ageInput").value),
        job: document.getElementById("jobInput").value,
        balance: Number(document.getElementById("balanceInput").value),
        duration: Number(document.getElementById("durationInput").value),
        contact: document.getElementById("contactInput").value,
        poutcome: document.getElementById("poutcomeInput").value,
        housing: document.getElementById("housingInput").value,
        education: document.getElementById("educationInput").value,
      };
      const res = await apiFetch("/api/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      document.getElementById("predictResultBox").classList.remove("hidden");
      document.getElementById("predHeadline").textContent =
        res.predicted_subscribe ? "Likely Term-Deposit Subscriber" : "Low Subscription Likelihood";
      const badge = document.getElementById("predTierBadge");
      badge.textContent = res.propensity_tier;
      badge.className = "tier-pill tier-" + res.propensity_tier;
      document.getElementById("predProbText").textContent = `${res.probability_pct}% Subscription Probability`;
      document.getElementById("predDriversText").textContent =
        "Top Feature Drivers: " + res.top_drivers.map((d) => `${d.feature} (${d.impact >= 0 ? "+" : ""}${d.impact})`).join(", ");
      await loadAnalyticsAndLeads();
    } catch (err) {
      setStatus(err.message, "err");
    }
  });

  document.getElementById("presetHighBtn").addEventListener("click", () => {
    document.getElementById("ageInput").value = "62";
    document.getElementById("jobInput").value = "retired";
    document.getElementById("balanceInput").value = "6400";
    document.getElementById("durationInput").value = "840";
    document.getElementById("contactInput").value = "cellular";
    document.getElementById("poutcomeInput").value = "success";
    document.getElementById("housingInput").value = "no";
    document.getElementById("educationInput").value = "tertiary";
  });

  document.getElementById("presetLowBtn").addEventListener("click", () => {
    document.getElementById("ageInput").value = "31";
    document.getElementById("jobInput").value = "blue-collar";
    document.getElementById("balanceInput").value = "80";
    document.getElementById("durationInput").value = "45";
    document.getElementById("contactInput").value = "unknown";
    document.getElementById("poutcomeInput").value = "failure";
    document.getElementById("housingInput").value = "yes";
    document.getElementById("educationInput").value = "primary";
  });

  refreshLeadsBtn.addEventListener("click", loadAnalyticsAndLeads);
})();
