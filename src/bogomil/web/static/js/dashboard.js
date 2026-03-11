/**
 * Dashboard live updates via Server-Sent Events.
 */

// SSE connection for live status updates
let eventSource = null;

function connectSSE() {
    if (eventSource) eventSource.close();

    eventSource = new EventSource('/sse/status');

    eventSource.onmessage = function(event) {
        const data = JSON.parse(event.data);
        updateDashboard(data);
    };

    eventSource.onerror = function() {
        // Reconnect after 5s
        setTimeout(connectSSE, 5000);
    };
}

function updateDashboard(s) {
    // Summary stats
    setText('stat-completed', s.overall_completed);
    setText('stat-elapsed', s.elapsed_fmt);
    setText('stat-eta', s.eta_fmt);
    setText('stat-phase', s.phase_label);
    setText('stat-ram', `${s.resources.ram_used_gb.toFixed(1)} / ${s.resources.ram_total_gb.toFixed(1)} GB`);

    // Progress bars
    setBar('overall-bar', s.overall_pct);
    setText('progress-pct', `${Math.round(s.overall_pct)}%`);
    setBar('phase-bar', s.phase_pct);
    setBar('ram-bar', s.resources.ram_pct);

    // RAM bar color
    const ramBar = document.getElementById('ram-bar');
    if (ramBar) {
        ramBar.className = 'progress-bar ' +
            (s.resources.ram_pct > 85 ? 'red' : s.resources.ram_pct > 70 ? 'amber' : 'teal');
    }

    // Workers
    const container = document.getElementById('workers-container');
    if (container && s.workers && s.workers.length > 0) {
        container.innerHTML = s.workers.map(w => {
            let stateHtml;
            if (w.state === 'trial_complete') stateHtml = '<span class="badge badge-green">done</span>';
            else if (w.state === 'trial_pruned') stateHtml = '<span class="badge badge-amber">pruned</span>';
            else if (w.state === 'evaluating') stateHtml = '<span class="badge badge-blue">eval</span>';
            else if (w.state === 'error') stateHtml = '<span class="badge badge-red">error</span>';
            else stateHtml = `<span class="badge badge-gray">${w.state.substring(0, 8)}</span>`;

            let detail = '—';
            if (w.kl_divergence != null) {
                detail = `KL=${w.kl_divergence.toFixed(4)}`;
                if (w.kl_headline != null) detail += ` (1t=${w.kl_headline.toFixed(4)})`;
                if (w.refusals != null) detail += ` R=${w.refusals}`;
                if (w.entropy != null) detail += ` H=${w.entropy.toFixed(1)}`;
            } else if (w.message) {
                detail = w.message;
            }

            return `<div class="worker-row">
                <span class="worker-gpu">GPU ${w.gpu}</span>
                <span class="worker-state">${stateHtml}</span>
                <span class="worker-detail">${detail}</span>
            </div>`;
        }).join('');
    }
}

function setText(id, text) {
    const el = document.getElementById(id);
    if (el) el.textContent = text;
}

function setBar(id, pct) {
    const el = document.getElementById(id);
    if (el) el.style.width = `${Math.min(100, Math.max(0, pct))}%`;
}

// Log viewer
function refreshLog() {
    fetch('/sse/log')
        .then(r => r.text())
        .then(text => {
            const viewer = document.getElementById('log-viewer');
            if (viewer) {
                viewer.textContent = text || 'No log data available.';
                viewer.scrollTop = viewer.scrollHeight;
            }
        });
}

// Initialize
document.addEventListener('DOMContentLoaded', function() {
    connectSSE();
    refreshLog();
    // Auto-refresh log every 10s
    setInterval(refreshLog, 10000);
});
