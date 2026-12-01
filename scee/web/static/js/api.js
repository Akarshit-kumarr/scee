/* Thin client for the SCEE REST API.
   Auth rides on the HttpOnly cookie the gateway sets at login, so the browser
   never has to hold the JWT in JavaScript. */

const API = (() => {
  const BASE = '/api/v1';

  async function request(method, path, body, opts = {}) {
    const init = {
      method,
      headers: { 'Accept': 'application/json' },
      credentials: 'same-origin',
    };
    if (body !== undefined && body !== null) {
      init.headers['Content-Type'] = 'application/json';
      init.body = JSON.stringify(body);
    }

    const res = await fetch(BASE + path, init);

    if (res.status === 204) return null;

    let payload = null;
    const text = await res.text();
    if (text) {
      try { payload = JSON.parse(text); } catch { payload = { detail: text }; }
    }

    if (!res.ok) {
      if (res.status === 401 && !opts.allowAnonymous) {
        // Session expired or never existed.
        if (!location.pathname.startsWith('/login') && location.pathname !== '/') {
          location.href = '/login?next=' + encodeURIComponent(location.pathname);
        }
      }
      const detail = payload && payload.detail
        ? (typeof payload.detail === 'string' ? payload.detail : JSON.stringify(payload.detail))
        : `Request failed (${res.status})`;
      const err = new Error(detail);
      err.status = res.status;
      err.payload = payload;
      throw err;
    }
    return payload;
  }

  const qs = (params) => {
    const clean = Object.entries(params || {})
      .filter(([, v]) => v !== undefined && v !== null && v !== '');
    return clean.length ? '?' + new URLSearchParams(clean).toString() : '';
  };

  return {
    get: (p, params, opts) => request('GET', p + qs(params), null, opts),
    post: (p, body, opts) => request('POST', p, body ?? {}, opts),
    patch: (p, body) => request('PATCH', p, body ?? {}),
    del: (p) => request('DELETE', p),
    qs,

    // --- auth
    login: (email, password) => request('POST', '/auth/login', { email, password }, { allowAnonymous: true }),
    register: (payload) => request('POST', '/auth/register', payload, { allowAnonymous: true }),
    logout: () => request('POST', '/auth/logout', {}),
    me: () => request('GET', '/auth/me'),

    // --- events
    events: (params) => request('GET', '/events' + qs(params), null, { allowAnonymous: true }),
    event: (id) => request('GET', `/events/${id}`, null, { allowAnonymous: true }),
    createEvent: (payload) => request('POST', '/events', payload),
    updateEvent: (id, payload) => request('PATCH', `/events/${id}`, payload),
    cancelEvent: (id, reason) => request('POST', `/events/${id}/cancel`, { reason }),
    checkSchedule: (params) => request('GET', '/events/schedule/check' + qs(params)),
    registerFor: (id) => request('POST', `/events/${id}/register`, {}),
    cancelRegistration: (id) => request('DELETE', `/events/${id}/register`),
    roster: (id) => request('GET', `/events/${id}/roster`),
    liveStatus: (id) => request('GET', `/events/${id}/live`, null, { allowAnonymous: true }),
    occupancySeries: (id, limit) => request('GET', `/events/${id}/occupancy-series` + qs({ limit }), null, { allowAnonymous: true }),
    simulateOccupancy: (id, every) => request('POST', `/events/${id}/simulate-occupancy` + qs({ every_minutes: every }), {}),
    checkIn: (payload) => request('POST', '/events/check-in', payload),
    submitFeedback: (id, payload) => request('POST', `/events/${id}/feedback`, payload),
    feedbackAnalysis: (id) => request('GET', `/events/${id}/feedback`, null, { allowAnonymous: true }),
    venues: () => request('GET', '/venues', null, { allowAnonymous: true }),

    // --- ai
    recommendations: (limit) => request('GET', '/recommendations' + qs({ limit })),
    similar: (id, limit) => request('GET', `/events/${id}/similar` + qs({ limit }), null, { allowAnonymous: true }),
    chat: (message, language) => request('POST', '/chat', { message, language }, { allowAnonymous: true }),
    refreshModels: () => request('POST', '/models/refresh', {}),

    // --- analytics
    dashboard: () => request('GET', '/analytics/dashboard'),
    trend: (days) => request('GET', '/analytics/trend' + qs({ days })),
    breakdown: () => request('GET', '/analytics/breakdown'),
    liveOverview: () => request('GET', '/analytics/live'),
    campusFeedback: () => request('GET', '/analytics/campus-feedback'),
    mySummary: () => request('GET', '/analytics/me'),
    forecast: (id) => request('GET', `/analytics/forecast/${id}`),
    forecasts: (limit) => request('GET', '/analytics/forecast' + qs({ limit })),
    resourcePlan: (id) => request('GET', `/analytics/resource-plan/${id}`),
    report: (id, regenerate) => request('GET', `/reports/${id}` + qs({ regenerate })),

    // --- me
    myRegistrations: () => request('GET', '/me/registrations'),
    myNotifications: (limit) => request('GET', '/me/notifications' + qs({ limit })),
    markNotificationsRead: () => request('POST', '/me/notifications/read', {}),
    myCertificates: () => request('GET', '/certificates'),
    claimCertificate: (id) => request('POST', `/certificates/${id}`, {}),
    certificateText: (serial) => request('GET', `/certificates/${serial}/text`),
    verifyCertificate: (serial) => request('GET', `/certificates/verify/${serial}`, null, { allowAnonymous: true }),

    // --- admin
    adminOverview: () => request('GET', '/admin/overview'),
    adminAudit: (limit) => request('GET', '/admin/audit' + qs({ limit })),
    adminUsers: (role) => request('GET', '/admin/users' + qs({ role })),
    setUserRole: (id, role) => request('POST', `/admin/users/${id}/role` + qs({ role }), {}),
  };
})();
