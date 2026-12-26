// Small helpers. Every page also works without them, except the live progress page.
document.addEventListener('submit', (e) => {
  const f = e.target;
  if (f.dataset.confirm && !confirm(f.dataset.confirm)) { e.preventDefault(); return; }
  if (f.dataset.slow !== undefined) {
    const s = document.getElementById('spinner');
    s.firstElementChild.textContent = f.dataset.slow || 'Working…';
    s.style.display = 'flex';
  }
});
window.addEventListener('pageshow', () => { const s = document.getElementById('spinner'); if (s) s.style.display = 'none'; });

// Useful / Not useful
document.addEventListener('click', async (e) => {
  const b = e.target.closest('.vote button');
  if (!b) return;
  const box = b.parentElement, was = b.getAttribute('aria-pressed') === 'true';
  const value = was ? 0 : Number(b.dataset.value), said = box.nextElementSibling;
  box.querySelectorAll('button').forEach((x) => { x.disabled = true; });
  try {
    const r = await fetch(box.dataset.url, {method: 'POST', body: new URLSearchParams({value}), headers: {Accept: 'application/json'}});
    const j = await r.json();
    if (!r.ok) throw new Error(j.error);
    box.querySelectorAll('button').forEach((x) => x.setAttribute('aria-pressed', String(!!value && Number(x.dataset.value) === value)));
    said.textContent = value > 0 ? 'Thanks. Similar news will rank higher.' : value < 0 ? 'Thanks. Similar news will rank lower.' : '';
  } catch (err) { said.textContent = err.message || 'That was not saved. Please try again.'; }
  box.querySelectorAll('button').forEach((x) => { x.disabled = false; });
});

// Other long jobs: show progress, then reload once.
async function watchJobs() {
  const els = [...document.querySelectorAll('[data-job]')];
  if (!els.length) return;
  let busy = false;
  for (const el of els) {
    try {
      const j = await (await fetch('/api/c/' + el.dataset.company + '/jobs/' + el.dataset.job)).json();
      el.querySelector('.p').textContent = j.progress || '';
      if (j.status === 'running') busy = true;
    } catch (_) { busy = true; }
  }
  if (busy) setTimeout(watchJobs, 2500); else location.reload();
}

// First scan of a new company
async function watchScan(box) {
  const url = box.dataset.url, drive = box.dataset.drive === '1', items = box.querySelectorAll('.scan li');
  const msg = box.querySelector('.msg'), problem = box.querySelector('.problem');
  let failures = 0, working = false;
  const show = (s) => {
    items.forEach((li, n) => { li.className = n < s.done ? 'done' : n === s.done ? 'now' : ''; li.querySelector('.dot').textContent = n < s.done ? '✓' : ''; });
    msg.textContent = s.message || '';
    if (s.done >= s.total) { location.href = box.dataset.next; return true; }
    return false;
  };
  const step = async () => {
    working = true;
    try {
      const r = await fetch(url, {method: 'POST'}), s = await r.json();
      if (!r.ok || s.failed) failures++;
      if (r.ok) show(s);
    } catch (_) { failures++; }
    working = false;
  };
  const tick = async () => {
    try {
      const s = await (await fetch(url)).json();
      if (show(s)) return;
      if (!working && (drive || s.failed || s.status === 'waiting')) {
        if (s.failed && !drive) failures++;
        if (failures < 3) step();
      }
    } catch (_) { /* the network dropped for a moment; the next round tries again */ }
    if (failures >= 3) { problem.hidden = false; return; }
    setTimeout(tick, 1500);
  };
  tick();
}
document.addEventListener('DOMContentLoaded', () => {
  watchJobs();
  const box = document.querySelector('[data-scan]');
  if (box) watchScan(box);
});
