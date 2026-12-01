/* Shared UI helpers: toasts, formatting, Evara panel, notification tray. */

const UI = (() => {
  const toastEl = document.getElementById('toast');
  let toastTimer = null;

  function toast(message, kind = '') {
    if (!toastEl) return;
    toastEl.textContent = message;
    toastEl.className = 'toast ' + kind;
    toastEl.hidden = false;
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => { toastEl.hidden = true; }, 3800);
  }

  const esc = (s) => String(s ?? '').replace(/[&<>"']/g, (c) => (
    { '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]
  ));

  function fmtDate(value) {
    if (!value) return '—';
    const d = new Date(value);
    return d.toLocaleString(undefined, {
      weekday: 'short', day: 'numeric', month: 'short',
      hour: '2-digit', minute: '2-digit',
    });
  }

  function fmtDay(value) {
    if (!value) return '—';
    return new Date(value).toLocaleDateString(undefined,
      { day: 'numeric', month: 'short', year: 'numeric' });
  }

  function relative(value) {
    if (!value) return '';
    const diff = new Date(value) - new Date();
    const mins = Math.round(diff / 60000);
    const abs = Math.abs(mins);
    if (abs < 60) return mins >= 0 ? `in ${abs} min` : `${abs} min ago`;
    const hours = Math.round(mins / 60);
    if (Math.abs(hours) < 24) return hours >= 0 ? `in ${hours}h` : `${Math.abs(hours)}h ago`;
    const days = Math.round(hours / 24);
    return days >= 0 ? `in ${days}d` : `${Math.abs(days)}d ago`;
  }

  const pct = (v, digits = 0) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(digits)}%`);

  function meter(value, max, kind = '') {
    const width = Math.max(0, Math.min(100, max ? (value / max) * 100 : 0));
    return `<div class="meter ${kind}"><span style="width:${width}%"></span></div>`;
  }

  function bars(values, max) {
    const peak = max || Math.max(1, ...values);
    return `<div class="bars">${values.map((v) =>
      `<div style="height:${Math.max(2, (v / peak) * 100)}%" title="${v}"></div>`).join('')}</div>`;
  }

  function spark(values) {
    const peak = Math.max(1, ...values);
    return `<div class="spark">${values.map((v) =>
      `<div style="height:${Math.max(2, (v / peak) * 100)}%" title="${v}"></div>`).join('')}</div>`;
  }

  const sentimentChip = (label) => {
    const cls = label === 'positive' ? 'chip-good' : label === 'negative' ? 'chip-bad' : '';
    return `<span class="chip ${cls}">${esc(label)}</span>`;
  };

  function bandClass(percent) {
    if (percent >= 95) return 'bad';
    if (percent >= 80) return 'warn';
    return 'good';
  }

  function eventCard(event, extras = {}) {
    const score = extras.score !== undefined
      ? `<span class="score-pill">match ${Math.round(extras.score * 100)}</span>` : '';
    const reasons = (extras.reasons || []).length
      ? `<div class="reasons">${extras.reasons.map(esc).join(' · ')}</div>` : '';
    return `
      <article class="card event-card">
        <div class="title"><a href="/events/${event.id}">${esc(event.title)}</a></div>
        <div>
          <span class="chip chip-accent">${esc(event.category)}</span>
          ${event.department ? `<span class="chip">${esc(event.department)}</span>` : ''}
          ${event.is_paid ? `<span class="chip chip-warn">₹${event.price}</span>`
                          : '<span class="chip chip-good">free</span>'}
        </div>
        <div class="meta">${fmtDate(event.starts_at)} · ${relative(event.starts_at)}</div>
        ${reasons}
        <div class="foot">
          ${score}
          <a class="btn btn-sm" href="/events/${event.id}">Details</a>
        </div>
      </article>`;
  }

  async function guard(promise, { loading, onError } = {}) {
    try {
      return await promise;
    } catch (err) {
      if (err.status !== 401) {
        if (onError) onError(err); else toast(err.message, 'bad');
        if (loading) loading.innerHTML = `<div class="alert bad">${esc(err.message)}</div>`;
      }
      return null;
    }
  }

  return {
    toast, esc, fmtDate, fmtDay, relative, pct, meter, bars, spark,
    sentimentChip, bandClass, eventCard, guard,
  };
})();

/* ---------------- sign out ---------------- */
document.getElementById('logoutBtn')?.addEventListener('click', async () => {
  try { await API.logout(); } catch { /* cookie is cleared regardless */ }
  location.href = '/';
});

/* ---------------- notification tray ---------------- */
(() => {
  const bell = document.getElementById('bell');
  const tray = document.getElementById('notifyTray');
  const list = document.getElementById('notifyList');
  const count = document.getElementById('bellCount');
  if (!bell || !tray) return;

  async function refreshBadge() {
    const data = await UI.guard(API.myNotifications(1));
    if (!data) return;
    if (data.unread > 0) {
      count.textContent = data.unread > 9 ? '9+' : data.unread;
      count.hidden = false;
    } else {
      count.hidden = true;
    }
  }

  async function render() {
    list.innerHTML = '<div class="loading">Loading…</div>';
    const data = await UI.guard(API.myNotifications(30));
    if (!data) return;
    list.innerHTML = data.notifications.length
      ? data.notifications.map((n) => `
          <div class="notif ${n.read ? '' : 'unread'}">
            <div class="t">${UI.esc(n.title)}</div>
            <div class="b">${UI.esc(n.body)}</div>
            <div class="d">${UI.relative(n.created_at)}${n.event_id
              ? ` · <a href="/events/${n.event_id}">open event</a>` : ''}</div>
          </div>`).join('')
      : '<div class="notif"><div class="b">Nothing here yet.</div></div>';
  }

  bell.addEventListener('click', () => {
    tray.hidden = !tray.hidden;
    if (!tray.hidden) render();
  });

  document.getElementById('markRead')?.addEventListener('click', async () => {
    await UI.guard(API.markNotificationsRead());
    await render();
    await refreshBadge();
  });

  document.addEventListener('click', (e) => {
    if (!tray.hidden && !tray.contains(e.target) && !bell.contains(e.target)) tray.hidden = true;
  });

  refreshBadge();
  setInterval(refreshBadge, 60000);
})();

/* ---------------- Evara assistant ---------------- */
(() => {
  const fab = document.getElementById('evaraFab');
  const panel = document.getElementById('evaraPanel');
  const log = document.getElementById('evaraLog');
  const form = document.getElementById('evaraForm');
  const input = document.getElementById('evaraInput');
  const lang = document.getElementById('evaraLang');
  if (!fab || !panel) return;

  let greeted = false;

  function bubble(text, who, extra = '') {
    const div = document.createElement('div');
    div.className = `bubble ${who}`;
    div.innerHTML = UI.esc(text).replace(/\n/g, '<br>') + extra;
    log.appendChild(div);
    log.scrollTop = log.scrollHeight;
    return div;
  }

  function quickRow(actions) {
    if (!actions || !actions.length) return;
    const wrap = document.createElement('div');
    wrap.className = 'quick';
    actions.forEach((label) => {
      const btn = document.createElement('button');
      btn.type = 'button';
      btn.textContent = label;
      btn.addEventListener('click', () => {
        const m = label.match(/#(\d+)/);
        if (/^Register for event/i.test(label) && m) { location.href = `/events/${m[1]}`; return; }
        if (/^Show venue for event/i.test(label) && m) { location.href = `/events/${m[1]}`; return; }
        if (/recommended/i.test(label)) { location.href = '/dashboard'; return; }
        if (/certificates/i.test(label)) { location.href = '/dashboard#certificates'; return; }
        if (/all events|Browse/i.test(label)) { location.href = '/events'; return; }
        input.value = label;
        form.requestSubmit();
      });
      wrap.appendChild(btn);
    });
    log.appendChild(wrap);
    log.scrollTop = log.scrollHeight;
  }

  function open() {
    panel.hidden = false;
    fab.hidden = true;
    input.focus();
    if (!greeted) {
      greeted = true;
      bubble('Hi, I am Evara. Ask me about events, registration, venues or certificates.', 'bot');
      quickRow(['What events are happening this week?', 'How do I get my certificate?',
                'Where is the Main Auditorium?']);
    }
  }

  fab.addEventListener('click', open);
  document.getElementById('evaraClose')?.addEventListener('click', () => {
    panel.hidden = true;
    fab.hidden = false;
  });

  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const message = input.value.trim();
    if (!message) return;
    bubble(message, 'me');
    input.value = '';
    const thinking = bubble('…', 'bot');

    try {
      const res = await API.chat(message, lang.value);
      const sources = (res.sources || []).length
        ? `<div class="srcs">Sources: ${res.sources.map((s) => UI.esc(s.title)).join(' · ')}</div>`
        : '';
      const conf = `<div class="conf">confidence ${(res.confidence * 100).toFixed(0)}%` +
        (res.escalated ? ' · escalated to a coordinator' : '') +
        ` · ${UI.esc(res.generated_by)}</div>`;
      thinking.innerHTML = UI.esc(res.answer).replace(/\n/g, '<br>') + sources + conf;
      quickRow(res.suggested_actions);
    } catch (err) {
      thinking.innerHTML = UI.esc(err.message);
    }
    log.scrollTop = log.scrollHeight;
  });
})();
