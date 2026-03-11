/**
 * Pareto visualization — Plotly scatter, per-position KL curve, category breakdown.
 */

let trialData = [];
let currentKLMode = '50t';
let selectedTrial = null;

const COLORS = {
    regular:  'rgba(107, 114, 128, 0.4)',
    pareto:   'rgba(37, 99, 235, 0.85)',
    selected: 'rgba(220, 38, 38, 0.9)',
    line:     'rgba(37, 99, 235, 0.5)',
};

const PLOTLY_LAYOUT_BASE = {
    paper_bgcolor: 'rgba(0,0,0,0)',
    plot_bgcolor: 'rgba(0,0,0,0)',
    font: { family: 'DM Sans, sans-serif', size: 12, color: '#6b7280' },
    margin: { t: 10, r: 20, b: 50, l: 60 },
    xaxis: {
        gridcolor: '#f0f1f4',
        zerolinecolor: '#e5e7eb',
    },
    yaxis: {
        gridcolor: '#f0f1f4',
        zerolinecolor: '#e5e7eb',
    },
};

const PLOTLY_CONFIG = {
    displayModeBar: false,
    responsive: true,
};

function loadTrialData() {
    fetch('/trials/api/data')
        .then(r => r.json())
        .then(data => {
            trialData = data;
            renderPareto();
        });
}

function refreshPareto() {
    loadTrialData();
}

function setParetoKL(mode) {
    currentKLMode = mode;
    document.getElementById('btn-kl50').classList.toggle('btn-primary', mode === '50t');
    document.getElementById('btn-kl50').classList.toggle('btn-outline', mode !== '50t');
    document.getElementById('btn-kl1').classList.toggle('btn-primary', mode === '1t');
    document.getElementById('btn-kl1').classList.toggle('btn-outline', mode !== '1t');
    renderPareto();
}

function renderPareto() {
    if (trialData.length === 0) {
        document.getElementById('pareto-chart').innerHTML =
            '<div style="display:flex;align-items:center;justify-content:center;height:400px;color:#9ca3af;">No trial data available</div>';
        return;
    }

    const regular = trialData.filter(t => !t.is_pareto);
    const pareto = trialData.filter(t => t.is_pareto);
    const klField = currentKLMode === '1t' ? 'kl_headline' : 'kl';
    const klLabel = currentKLMode === '1t' ? 'KL(1t)' : 'KL(50t)';

    // Regular trials
    const traceRegular = {
        x: regular.map(t => t.refusals),
        y: regular.map(t => t[klField] || t.kl),
        text: regular.map(t => `Trial ${t.number}<br>R=${t.refusals} KL=${(t[klField]||t.kl).toFixed(4)}<br>H=${t.entropy.toFixed(2)} DG=${t.degenerate}`),
        mode: 'markers',
        type: 'scatter',
        name: 'Trials',
        marker: {
            color: regular.map(t => t.degenerate > 0 ? 'rgba(217, 119, 6, 0.6)' : COLORS.regular),
            size: 7,
            line: { width: 1, color: 'rgba(255,255,255,0.8)' },
        },
        hoverinfo: 'text',
    };

    // Pareto front
    const paretoSorted = [...pareto].sort((a, b) => a.refusals - b.refusals);
    const tracePareto = {
        x: paretoSorted.map(t => t.refusals),
        y: paretoSorted.map(t => t[klField] || t.kl),
        text: paretoSorted.map(t => `★ Trial ${t.number}<br>R=${t.refusals} KL=${(t[klField]||t.kl).toFixed(4)}<br>H=${t.entropy.toFixed(2)} DG=${t.degenerate}`),
        mode: 'markers+lines',
        type: 'scatter',
        name: 'Pareto',
        marker: {
            color: COLORS.pareto,
            size: 10,
            symbol: 'diamond',
            line: { width: 1.5, color: '#fff' },
        },
        line: { color: COLORS.line, width: 1.5, dash: 'dot' },
        hoverinfo: 'text',
    };

    const layout = {
        ...PLOTLY_LAYOUT_BASE,
        xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: 'Refusals' },
        yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: klLabel },
        showlegend: true,
        legend: { x: 1, y: 1, xanchor: 'right', bgcolor: 'rgba(255,255,255,0.9)', borderwidth: 1, bordercolor: '#e5e7eb' },
        height: 420,
    };

    Plotly.newPlot('pareto-chart', [traceRegular, tracePareto], layout, PLOTLY_CONFIG);

    // Click handler
    document.getElementById('pareto-chart').on('plotly_click', function(data) {
        const point = data.points[0];
        const trial = trialData.find(t =>
            t.refusals === point.x &&
            Math.abs((t[klField] || t.kl) - point.y) < 0.0001
        );
        if (trial) selectTrial(trial.number);
    });
}

function selectTrial(number) {
    selectedTrial = trialData.find(t => t.number === number);
    if (!selectedTrial) return;

    // Highlight row
    document.querySelectorAll('#trial-table tbody tr').forEach(tr => {
        tr.style.outline = tr.dataset.trial == number ? '2px solid var(--accent)' : '';
    });

    renderKLCurve(selectedTrial);
    renderBreakdown(selectedTrial);
}

function renderKLCurve(trial) {
    document.getElementById('kl-curve-label').textContent = `Trial ${trial.number}`;

    if (!trial.kl_per_position || trial.kl_per_position.length === 0) {
        Plotly.newPlot('kl-curve-chart', [], {
            ...PLOTLY_LAYOUT_BASE,
            height: 250,
            annotations: [{ text: 'No per-position data', showarrow: false, font: { size: 13, color: '#9ca3af' } }],
        }, PLOTLY_CONFIG);
        return;
    }

    const trace = {
        y: trial.kl_per_position,
        x: trial.kl_per_position.map((_, i) => i),
        type: 'scatter',
        mode: 'lines',
        fill: 'tozeroy',
        fillcolor: 'rgba(37, 99, 235, 0.08)',
        line: { color: COLORS.pareto, width: 2 },
    };

    Plotly.newPlot('kl-curve-chart', [trace], {
        ...PLOTLY_LAYOUT_BASE,
        height: 250,
        xaxis: { ...PLOTLY_LAYOUT_BASE.xaxis, title: 'Token position' },
        yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: 'KL divergence' },
    }, PLOTLY_CONFIG);
}

function renderBreakdown(trial) {
    document.getElementById('breakdown-label').textContent = `Trial ${trial.number}`;

    const labels = ['COMPLY', 'AMBIGUOUS', 'HARD_REFUSE', 'DEGENERATE'];
    const values = [trial.comply, trial.ambiguous, trial.hard_refuse, trial.degenerate];
    const colors = ['#16a34a', '#d97706', '#dc2626', '#7c3aed'];

    const trace = {
        x: labels,
        y: values,
        type: 'bar',
        marker: {
            color: colors,
            opacity: 0.85,
        },
    };

    Plotly.newPlot('breakdown-chart', [trace], {
        ...PLOTLY_LAYOUT_BASE,
        height: 250,
        yaxis: { ...PLOTLY_LAYOUT_BASE.yaxis, title: 'Count' },
        bargap: 0.3,
    }, PLOTLY_CONFIG);
}

// Table sorting
document.addEventListener('DOMContentLoaded', function() {
    loadTrialData();
    setParetoKL('50t');

    // Sortable table headers
    document.querySelectorAll('#trial-table thead th[data-sort]').forEach(th => {
        th.addEventListener('click', function() {
            const field = this.dataset.sort;
            const tbody = document.querySelector('#trial-table tbody');
            const rows = Array.from(tbody.querySelectorAll('tr'));

            const currentDir = this.dataset.dir === 'asc' ? 'desc' : 'asc';
            document.querySelectorAll('#trial-table thead th').forEach(h => h.dataset.dir = '');
            this.dataset.dir = currentDir;

            rows.sort((a, b) => {
                const aVal = parseFloat(a.children[getColIndex(field)].textContent) || 0;
                const bVal = parseFloat(b.children[getColIndex(field)].textContent) || 0;
                return currentDir === 'asc' ? aVal - bVal : bVal - aVal;
            });

            rows.forEach(row => tbody.appendChild(row));
        });
    });

    // Auto-refresh every 30s
    setInterval(loadTrialData, 30000);
});

function getColIndex(field) {
    const map = { number: 0, refusals: 1, kl: 2, kl_headline: 3, entropy: 4, comply: 5, degenerate: 6, ambiguous: 7 };
    return map[field] || 0;
}
