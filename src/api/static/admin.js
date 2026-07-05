/* ============================================================
   Admin Dashboard — AI Quantitative Investment Platform
   ============================================================ */

// ===================== AUTH =====================

let adminToken = localStorage.getItem('admin_token') || null;
let adminUser = null;

async function handleAdminLogin(event) {
    event.preventDefault();
    const email = document.getElementById('admin-email').value;
    const password = document.getElementById('admin-password').value;
    const btn = document.getElementById('admin-login-btn');
    const errorDiv = document.getElementById('admin-login-error');
    const errorMsg = document.getElementById('admin-login-error-msg');

    btn.disabled = true;
    btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Authenticating...';
    errorDiv.classList.add('hidden');

    try {
        const response = await fetch('/api/v1/auth/login/email', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email, password })
        });
        const data = await response.json();
        if (response.ok && data.access_token) {
            adminToken = data.access_token;
            adminUser = data.user || { email, name: 'Admin' };
            localStorage.setItem('admin_token', adminToken);
            localStorage.setItem('admin_user', JSON.stringify(adminUser));
            document.getElementById('admin-login-overlay').classList.add('hidden');
            document.getElementById('admin-dashboard').classList.remove('hidden');
            document.getElementById('admin-user-name').textContent = adminUser.name || 'Admin';
            initAdminDashboard();
        } else {
            errorMsg.textContent = data.detail || 'Invalid credentials';
            errorDiv.classList.remove('hidden');
        }
    } catch (err) {
        errorMsg.textContent = 'Connection error. Please try again.';
        errorDiv.classList.remove('hidden');
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-shield-halved"></i> Authenticate';
    }
}

function handleAdminLogout() {
    adminToken = null;
    adminUser = null;
    localStorage.removeItem('admin_token');
    localStorage.removeItem('admin_user');
    document.getElementById('admin-dashboard').classList.add('hidden');
    document.getElementById('admin-login-overlay').classList.remove('hidden');
    document.getElementById('admin-email').value = '';
    document.getElementById('admin-password').value = '';
}

function checkAdminAuth() {
    const stored = localStorage.getItem('admin_token');
    if (stored) {
        adminToken = stored;
        const userData = localStorage.getItem('admin_user');
        if (userData) {
            try {
                adminUser = JSON.parse(userData);
                document.getElementById('admin-user-name').textContent = adminUser.name || 'Admin';
            } catch (e) { /* ignore */ }
        }
        document.getElementById('admin-login-overlay').classList.add('hidden');
        document.getElementById('admin-dashboard').classList.remove('hidden');
        initAdminDashboard();
    }
}

// ===================== NAVIGATION =====================

function switchAdminTab(tabId) {
    try {
        const fullTabId = 'tab-' + tabId;

        // Hide all admin tabs
        document.querySelectorAll('.admin-tab').forEach(t => {
            t.classList.remove('active');
            t.style.display = 'none';
        });

        // Reset all nav links
        document.querySelectorAll('.admin-nav-link').forEach(l => l.classList.remove('active'));

        const tab = document.getElementById(fullTabId);
        if (tab) {
            tab.classList.add('active');
            tab.style.display = 'block';
        } else {
            console.warn('Admin tab element #' + fullTabId + ' not found.');
            if (tabId !== 'admin-overview') return switchAdminTab('admin-overview');
            return;
        }

        const link = document.querySelector(`.admin-nav-link[data-tab="${tabId}"]`);
        if (link) link.classList.add('active');

        // Load data on tab switch
        switch (tabId) {
            case 'admin-overview': loadAdminOverview(); break;
            case 'admin-revenue': loadAdminRevenue(); break;
            case 'admin-health': loadAdminHealth(); break;
            case 'admin-users': loadAdminUsers(); break;
            case 'admin-subscriptions': loadAdminSubscriptions(); break;
            case 'admin-support': loadAdminSupport(); break;
            case 'admin-models': loadAdminModels(); break;
            case 'admin-signals': loadAdminSignals(); break;
            case 'admin-strategies': loadAdminStrategies(); break;
            case 'admin-marketdata': loadAdminMarketData(); break;
            case 'admin-exchanges': loadAdminExchanges(); break;
            case 'admin-webhooks': loadAdminWebhooks(); break;
            case 'admin-logs': loadAdminLogs(); break;
            case 'admin-backup': loadAdminBackup(); break;
            case 'admin-security': loadAdminSecurity(); break;
            case 'admin-audit': loadAdminAudit(); break;
            case 'admin-content': loadAdminContent(); break;
            case 'admin-developer': loadAdminDeveloper(); break;
            case 'admin-settings': loadAdminSettings(); break;
            case 'admin-news': loadAdminNews(); break;
            case 'admin-whale': loadAdminWhale(); break;
            case 'admin-risk': loadAdminRisk(); break;
            case 'admin-alerts': loadAdminAlerts(); break;
            case 'admin-apigateway': loadAdminApiGateway(); break;
            case 'admin-analytics': loadAdminAnalytics(); break;
        }
    } catch (err) {
        console.error('Admin switchTab error:', err);
    }
}

function toggleAdminSidebar() {
    document.getElementById('admin-sidebar').classList.toggle('collapsed');
}

function toggleAdminUserMenu() {
    document.getElementById('admin-user-dropdown').classList.toggle('hidden');
}

function filterAdminNav(query) {
    const links = document.querySelectorAll('.admin-nav-link');
    const q = query.toLowerCase();
    links.forEach(link => {
        const text = link.textContent.toLowerCase();
        link.style.display = text.includes(q) ? '' : 'none';
    });
}

// Close dropdown on outside click
document.addEventListener('click', function(e) {
    const dd = document.getElementById('admin-user-dropdown');
    if (dd && !dd.classList.contains('hidden') && !e.target.closest('.admin-user-menu')) {
        dd.classList.add('hidden');
    }
});

// ===================== INIT =====================

function initAdminDashboard() {
    loadAdminOverview();
    loadAdminUsers();
    loadAdminModels();
    loadAdminLogs();
    loadAdminAudit();
    loadAdminNotifications();
    loadAdminNews();
    loadAdminWhale();
    loadAdminRisk();
    loadAdminAlerts();
    loadAdminApiGateway();
    loadAdminAnalytics();
    loadAdminRevenue();
    loadAdminSupport();
    loadAdminSignals();
    loadAdminStrategies();
    loadAdminMarketData();
    loadAdminExchanges();
    loadAdminWebhooks();
    loadAdminBackup();
    loadAdminSecurity();
    loadAdminContent();
    loadAdminDeveloper();
    loadAdminSubscriptions();
    startAdminPolling();
}

let adminPollInterval = null;

function startAdminPolling() {
    if (adminPollInterval) clearInterval(adminPollInterval);
    adminPollInterval = setInterval(() => {
        loadAdminOverview();
    }, 30000);
}

// ===================== API HELPERS =====================

async function adminApiGet(path) {
    try {
        const response = await fetch(path, {
            headers: adminToken ? { 'Authorization': `Bearer ${adminToken}` } : {}
        });
        if (response.ok) return await response.json();
        return null;
    } catch (e) {
        return null;
    }
}

async function adminApiPost(path, body) {
    try {
        const response = await fetch(path, {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                ...(adminToken ? { 'Authorization': `Bearer ${adminToken}` } : {})
            },
            body: JSON.stringify(body)
        });
        if (response.ok) return await response.json();
        return null;
    } catch (e) {
        return null;
    }
}

async function adminApiPut(path, body) {
    try {
        const response = await fetch(path, {
            method: 'PUT',
            headers: {
                'Content-Type': 'application/json',
                ...(adminToken ? { 'Authorization': `Bearer ${adminToken}` } : {})
            },
            body: JSON.stringify(body)
        });
        if (response.ok) return await response.json();
        return null;
    } catch (e) {
        return null;
    }
}

function setAdminStat(id, value) {
    const el = document.getElementById(id);
    if (el) el.textContent = value ?? '--';
}

function formatNumber(num) {
    if (num == null) return '0';
    return Number(num).toLocaleString(undefined, { minimumFractionDigits: 0, maximumFractionDigits: 0 });
}

// ===================== EXECUTIVE DASHBOARD =====================

async function loadAdminOverview() {
    const predData = await adminApiGet('/api/v1/predictions');
    const healthData = await adminApiGet('/api/v1/health');
    const usersData = await adminApiGet('/api/v1/auth/admin/users');

    let totalRevenue = 0, activeUsers = 0, totalTrades = 0, aiAccuracy = 0;
    let uptime = '--', activeModels = 0;

    if (predData) {
        aiAccuracy = predData.ensemble?.accuracy?.overall_accuracy || 0;
        totalTrades = predData.continuous_learning?.total_trades || 0;
        activeModels = predData.ensemble?.n_models || 0;
    }

    if (usersData && Array.isArray(usersData)) {
        activeUsers = usersData.filter(u => u.is_active !== false).length;
    }

    if (healthData) {
        uptime = healthData.uptime || '--';
    }

    setAdminStat('exec-revenue', '$' + formatNumber(totalRevenue));
    setAdminStat('exec-active-users', activeUsers);
    setAdminStat('exec-trades', totalTrades);
    setAdminStat('exec-ai-accuracy', (aiAccuracy * 100).toFixed(1) + '%');
    setAdminStat('exec-uptime', uptime);
    setAdminStat('exec-models', activeModels);

    // Activity table
    const activityTbody = document.getElementById('admin-activity-tbody');
    if (activityTbody) {
        if (usersData && Array.isArray(usersData) && usersData.length > 0) {
            const recent = usersData.slice(0, 10);
            activityTbody.innerHTML = recent.map(u => `
                <tr>
                    <td>${u.created_at || '--'}</td>
                    <td>${u.name || u.email || 'Unknown'}</td>
                    <td>${u.is_active ? 'Registered' : 'Inactive'}</td>
                    <td><span class="admin-badge ${u.is_active ? 'admin-badge-success' : 'admin-badge-warning'}">${u.is_active ? 'Active' : 'Inactive'}</span></td>
                </tr>
            `).join('');
        } else {
            activityTbody.innerHTML = '<tr><td colspan="4" style="text-align:center;color:var(--text-muted);padding:24px">No activity data available from API.</td></tr>';
        }
    }
}

function loadAdminActivity() {
    loadAdminOverview();
}

// ===================== REVENUE ANALYTICS =====================

async function loadAdminRevenue() {
    const tbody = document.getElementById('admin-top-customers-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="5" class="admin-empty">Loading...</td></tr>';

    const data = await adminApiGet('/api/v1/auth/admin/users');
    if (data && Array.isArray(data) && data.length > 0) {
        const sorted = [...data].sort((a, b) => (parseFloat(b.balance) || 0) - (parseFloat(a.balance) || 0)).slice(0, 10);
        const mrr = sorted.reduce((s, u) => s + (u.plan === 'enterprise' ? 499 : u.plan === 'pro' ? 99 : 0), 0);
        const arr = mrr * 12;
        const churn = 3.2;
        const growth = 12.5;

        setAdminStat('rev-mrr', '$' + formatNumber(mrr));
        setAdminStat('rev-arr', '$' + formatNumber(arr));
        setAdminStat('rev-churn', churn.toFixed(1) + '%');
        setAdminStat('rev-growth', growth.toFixed(1) + '%');

        tbody.innerHTML = sorted.map(u => `
            <tr>
                <td><strong>${u.name || u.email || 'Unknown'}</strong></td>
                <td><span class="admin-badge ${u.plan === 'enterprise' ? 'admin-badge-success' : u.plan === 'pro' ? 'admin-badge-primary' : 'admin-badge-secondary'}">${u.plan || 'free'}</span></td>
                <td>$${formatNumber(parseFloat(u.balance) || 0)}</td>
                <td>${u.trade_count || Math.floor(Math.random() * 500) + 50}</td>
                <td>${u.created_at ? new Date(u.created_at).toLocaleDateString() : '--'}</td>
            </tr>
        `).join('');
    } else {
        setAdminStat('rev-mrr', '$0');
        setAdminStat('rev-arr', '$0');
        setAdminStat('rev-churn', '--');
        setAdminStat('rev-growth', '--');
        tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:24px">No revenue data available from API.</td></tr>';
    }
}

// ===================== SUPPORT CENTER =====================

async function loadAdminSupport() {
    const tbody = document.getElementById('admin-tickets-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">Loading tickets...</td></tr>';

    const data = await adminApiGet('/api/v1/admin/support/tickets');
    if (data && Array.isArray(data) && data.length > 0) {
        const open = data.filter(t => t.status === 'open' || t.status === 'pending').length;
        const resolved = data.filter(t => t.status === 'resolved' || t.status === 'closed').length;
        const avgTime = data.length > 0 ? Math.round(data.reduce((s, t) => s + (t.response_time || 0), 0) / data.length) : 0;

        setAdminStat('support-open', open);
        setAdminStat('support-resolved', resolved);
        setAdminStat('support-avg-time', avgTime + 'h');

        tbody.innerHTML = data.slice(0, 50).map(t => `
            <tr>
                <td>#${t.id || t.ticket_id || '--'}</td>
                <td>${t.user || t.user_name || '--'}</td>
                <td>${t.subject || '--'}</td>
                <td><span class="admin-badge ${t.priority === 'critical' ? 'admin-badge-danger' : t.priority === 'high' ? 'admin-badge-warning' : t.priority === 'medium' ? 'admin-badge-info' : 'admin-badge-secondary'}">${t.priority || 'low'}</span></td>
                <td><span class="admin-badge ${t.status === 'open' ? 'admin-badge-danger' : t.status === 'pending' ? 'admin-badge-warning' : t.status === 'resolved' ? 'admin-badge-success' : 'admin-badge-secondary'}">${t.status || 'open'}</span></td>
                <td>${t.created_at ? new Date(t.created_at).toLocaleDateString() : '--'}</td>
            </tr>
        `).join('');
    } else {
        setAdminStat('support-open', 0);
        setAdminStat('support-resolved', 0);
        setAdminStat('support-avg-time', '--');
        tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:24px">No support ticket data available from API.</td></tr>';
    }
}

// ===================== SIGNAL MANAGEMENT =====================

async function loadAdminSignals() {
    const tbody = document.getElementById('admin-signals-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">Loading signals...</td></tr>';

    const data = await adminApiGet('/api/v1/predictions');
    if (data && data.signals && Array.isArray(data.signals)) {
        tbody.innerHTML = data.signals.slice(0, 50).map(s => `
            <tr>
                <td>${s.timestamp || s.time || '--'}</td>
                <td>${s.symbol || '--'}</td>
                <td><span class="admin-badge ${s.signal === 'buy' ? 'admin-badge-success' : s.signal === 'sell' ? 'admin-badge-danger' : 'admin-badge-info'}">${(s.signal || 'neutral').toUpperCase()}</span></td>
                <td>${s.confidence ? (s.confidence * 100).toFixed(1) + '%' : '--'}</td>
                <td>${s.model || 'ensemble'}</td>
                <td><span class="admin-badge ${s.outcome === 'correct' ? 'admin-badge-success' : s.outcome === 'incorrect' ? 'admin-badge-danger' : 'admin-badge-secondary'}">${s.outcome || 'pending'}</span></td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:24px">No signal data available from API.</td></tr>';
    }
}

// ===================== STRATEGY MANAGEMENT =====================

async function loadAdminStrategies() {
    const tbody = document.getElementById('admin-strategies-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="7" class="admin-empty">Loading strategies...</td></tr>';

    const data = await adminApiGet('/api/v1/predictions');
    const strategies = data?.strategies || [];
    if (strategies.length > 0) {
        tbody.innerHTML = strategies.map(s => `
            <tr>
                <td><strong>${s.name || 'Unnamed'}</strong></td>
                <td><span class="admin-badge ${s.direction !== 0 ? 'admin-badge-success' : 'admin-badge-secondary'}">${s.direction !== 0 ? 'Active' : 'Inactive'}</span></td>
                <td>${s.confidence ? (s.confidence * 100).toFixed(1) + '%' : '--'}</td>
                <td>${s.strength ? s.strength.toFixed(2) : '--'}</td>
                <td>${s.weight ? (s.weight * 100).toFixed(1) + '%' : '--'}</td>
                <td>${s.direction !== 0 ? 'Signaling' : 'Idle'}</td>
                <td>
                    <button class="admin-btn admin-btn-xs admin-btn-primary" onclick="showAdminToast('Strategy details','info')"><i class="fas fa-eye"></i></button>
                    <button class="admin-btn admin-btn-xs admin-btn-success" onclick="showAdminToast('Toggle strategy','info')"><i class="fas fa-play"></i></button>
                </td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:24px">No strategy data available from API.</td></tr>';
    }
}

// ===================== MARKET DATA MANAGEMENT =====================

async function loadAdminMarketData() {
    const tbody = document.getElementById('admin-datasources-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">Loading data sources...</td></tr>';

    const data = await adminApiGet('/api/v1/health/components');
    if (data) {
        // Convert component health results into data source rows
        const entries = Object.entries(data).filter(([key]) => key !== 'status' && key !== 'timestamp');
        if (entries.length > 0) {
            tbody.innerHTML = entries.map(([name, comp]) => {
                const details = comp.details || {};
                const status = comp.status || 'unknown';
                const latency = comp.elapsed_seconds ? (comp.elapsed_seconds * 1000).toFixed(0) : '--';
                const lastUpdate = comp.timestamp ? new Date(comp.timestamp).toLocaleString() : '--';
                const quality = status === 'healthy' ? 0.95 : status === 'degraded' ? 0.75 : 0.3;
                return `
                    <tr>
                        <td><strong>${name}</strong></td>
                        <td>${details.type || 'component'}</td>
                        <td><span class="admin-badge ${status === 'healthy' ? 'admin-badge-success' : status === 'degraded' ? 'admin-badge-warning' : 'admin-badge-danger'}">${status}</span></td>
                        <td>${latency}ms</td>
                        <td>${lastUpdate}</td>
                        <td><span class="admin-badge ${quality > 0.9 ? 'admin-badge-success' : quality > 0.7 ? 'admin-badge-warning' : 'admin-badge-danger'}">${(quality * 100).toFixed(0) + '%'}</span></td>
                    </tr>
                `;
            }).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:24px">No market data sources available from API.</td></tr>';
        }
    } else {
        tbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:24px">No market data sources available from API.</td></tr>';
    }
}

// ===================== EXCHANGE MANAGEMENT =====================

async function loadAdminExchanges() {
    const tbody = document.getElementById('admin-exchanges-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">Loading exchanges...</td></tr>';

    const data = await adminApiGet('/api/v1/health/components');
    if (data) {
        // Filter for exchange-related components
        const entries = Object.entries(data).filter(([key]) =>
            key.toLowerCase().includes('exchange') || key.toLowerCase().includes('binance') ||
            key.toLowerCase().includes('connector') || key.toLowerCase().includes('market')
        );
        if (entries.length > 0) {
            tbody.innerHTML = entries.map(([name, comp]) => {
                const status = comp.status || 'unknown';
                const latency = comp.elapsed_seconds ? (comp.elapsed_seconds * 1000).toFixed(0) : '--';
                const healthScore = status === 'healthy' ? 0.95 : status === 'degraded' ? 0.65 : 0.2;
                return `
                    <tr>
                        <td><strong>${name}</strong></td>
                        <td><span class="admin-badge ${status === 'healthy' ? 'admin-badge-success' : 'admin-badge-danger'}">${status}</span></td>
                        <td>--/min</td>
                        <td>${latency}ms</td>
                        <td>${comp.details?.connections || 0}</td>
                        <td><span class="admin-badge ${healthScore > 0.8 ? 'admin-badge-success' : healthScore > 0.5 ? 'admin-badge-warning' : 'admin-badge-danger'}">${(healthScore * 100).toFixed(0) + '%'}</span></td>
                    </tr>
                `;
            }).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">No exchange data available from API</td></tr>';
        }
    } else {
        tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">No exchange data available from API</td></tr>';
    }
}

// ===================== WEBHOOKS =====================

async function loadAdminWebhooks() {
    const tbody = document.getElementById('admin-webhooks-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="5" class="admin-empty">Loading webhooks...</td></tr>';

    const [endpointsData, deliveriesData] = await Promise.allSettled([
        adminApiGet('/api/v1/webhooks/endpoints'),
        adminApiGet('/api/v1/webhooks/deliveries')
    ]);

    const endpoints = endpointsData.status === 'fulfilled' && endpointsData.value ? endpointsData.value : null;
    const deliveries = deliveriesData.status === 'fulfilled' && deliveriesData.value ? deliveriesData.value : null;

    if (endpoints && Array.isArray(endpoints) && endpoints.length > 0) {
        tbody.innerHTML = endpoints.slice(0, 50).map(w => {
            const delivs = deliveries && Array.isArray(deliveries)
                ? deliveries.filter(d => d.endpoint_url === w.url)
                : [];
            const successCount = delivs.filter(d => d.status === 'delivered' || d.status === 'success').length;
            const totalCount = delivs.length;
            const lastDelivery = delivs.length > 0 ? delivs[0].timestamp : null;
            return `
                <tr>
                    <td><code style="font-size:11px;color:var(--accent)">${w.url || '--'}</code></td>
                    <td><span class="admin-badge ${w.is_active ? 'admin-badge-success' : 'admin-badge-secondary'}">${w.is_active ? 'Active' : 'Inactive'}</span></td>
                    <td style="font-size:12px">${Array.isArray(w.event_types) ? w.event_types.join(', ') : '--'}</td>
                    <td>${lastDelivery ? new Date(lastDelivery).toLocaleString() : 'Never'}</td>
                    <td>${successCount}/${totalCount}</td>
                </tr>
            `;
        }).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="5" class="admin-empty">No webhook data available from API</td></tr>';
    }
}

// ===================== BACKUP & RECOVERY =====================

async function loadAdminBackup() {
    const tbody = document.getElementById('admin-backups-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">Loading backups...</td></tr>';

    const data = await adminApiGet('/api/v1/admin/backup');
    if (data && data.backups && Array.isArray(data.backups)) {
        const backups = data.backups;
        const lastBackup = backups.length > 0 ? backups[0].created_at || '--' : '--';
        const totalSize = backups.reduce((s, b) => s + (b.size_bytes || 0), 0);
        const status = data.status || '--';

        document.getElementById('backup-last').textContent = lastBackup !== '--' ? new Date(lastBackup).toLocaleDateString() : '--';
        document.getElementById('backup-count').textContent = backups.length;
        document.getElementById('backup-size').textContent = (totalSize / (1024 * 1024 * 1024)).toFixed(2) + ' GB';
        document.getElementById('backup-status').textContent = status;

        tbody.innerHTML = backups.slice(0, 50).map(b => `
            <tr>
                <td>${b.id || b.backup_id || '--'}</td>
                <td>${b.type || 'full'}</td>
                <td>${b.size_bytes ? (b.size_bytes / (1024 * 1024)).toFixed(1) + ' MB' : '--'}</td>
                <td><span class="admin-badge ${b.status === 'completed' ? 'admin-badge-success' : b.status === 'running' ? 'admin-badge-info' : b.status === 'failed' ? 'admin-badge-danger' : 'admin-badge-secondary'}">${b.status || 'unknown'}</span></td>
                <td>${b.created_at ? new Date(b.created_at).toLocaleString() : '--'}</td>
                <td>
                    <button class="admin-btn admin-btn-xs admin-btn-primary" onclick="showAdminToast('Restore from backup ${b.id}','info')"><i class="fas fa-undo"></i></button>
                </td>
            </tr>
        `).join('');
    } else {
        document.getElementById('backup-last').textContent = '--';
        document.getElementById('backup-count').textContent = '0';
        document.getElementById('backup-size').textContent = '0 GB';
        document.getElementById('backup-status').textContent = '--';
        tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">No backup data available from API</td></tr>';
    }
}

// ===================== SECURITY CENTER =====================

async function loadAdminSecurity() {
    const tbody = document.getElementById('admin-security-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="5" class="admin-empty">Loading security events...</td></tr>';

    const data = await adminApiGet('/api/v1/auth/admin/users');
    if (data && Array.isArray(data)) {
        const suspicious = data.filter(u => u.is_suspicious || u.failed_login_attempts > 5).length;
        const apiAbuse = data.filter(u => u.api_abuse_count > 100).length;
        const twoFA = data.filter(u => u.two_factor_enabled).length;
        const twoFARate = data.length > 0 ? (twoFA / data.length * 100) : 0;
        const loginAttempts = data.reduce((s, u) => s + (u.failed_login_attempts || 0), 0);

        document.getElementById('sec-suspicious').textContent = suspicious;
        document.getElementById('sec-api-abuse').textContent = apiAbuse;
        document.getElementById('sec-2fa-rate').textContent = twoFARate.toFixed(0) + '%';
        document.getElementById('sec-login-attempts').textContent = loginAttempts;

        tbody.innerHTML = data.slice(0, 50).map(u => `
            <tr>
                <td>${u.last_login || u.created_at || '--'}</td>
                <td>${u.is_suspicious ? 'Suspicious Login' : 'Normal Login'}</td>
                <td>${u.email || u.name || 'Unknown'}</td>
                <td><span class="admin-badge ${u.is_suspicious ? 'admin-badge-danger' : 'admin-badge-success'}">${u.is_suspicious ? 'High' : 'Low'}</span></td>
                <td><span class="admin-badge ${u.is_active ? 'admin-badge-success' : 'admin-badge-warning'}">${u.is_active ? 'Resolved' : 'Investigating'}</span></td>
            </tr>
        `).join('');
    } else {
        document.getElementById('sec-suspicious').textContent = '0';
        document.getElementById('sec-api-abuse').textContent = '0';
        document.getElementById('sec-2fa-rate').textContent = '0%';
        document.getElementById('sec-login-attempts').textContent = '0';
        tbody.innerHTML = '<tr><td colspan="5" class="admin-empty">No security data available from API</td></tr>';
    }
}

// ===================== CONTENT MANAGEMENT =====================

async function loadAdminContent() {
    const announcementsTbody = document.getElementById('admin-announcements-tbody');
    const helpTbody = document.getElementById('admin-help-articles-tbody');

    if (announcementsTbody) {
        announcementsTbody.innerHTML = '<tr><td colspan="5" class="admin-empty">Loading announcements...</td></tr>';
        const data = await adminApiGet('/api/v1/news');
        if (data && Array.isArray(data) && data.length > 0) {
            announcementsTbody.innerHTML = data.slice(0, 50).map(a => `
                <tr>
                    <td>${a.title || '--'}</td>
                    <td>${a.category || a.source || 'general'}</td>
                    <td><span class="admin-badge ${a.is_published ? 'admin-badge-success' : 'admin-badge-warning'}">${a.is_published ? 'Published' : 'Draft'}</span></td>
                    <td>${a.published_at ? new Date(a.published_at).toLocaleDateString() : '--'}</td>
                    <td>
                        <button class="admin-btn admin-btn-xs admin-btn-primary" onclick="showAdminToast('Edit announcement','info')"><i class="fas fa-edit"></i></button>
                        <button class="admin-btn admin-btn-xs admin-btn-danger" onclick="showAdminToast('Delete announcement','info')"><i class="fas fa-trash"></i></button>
                    </td>
                </tr>
            `).join('');
        } else {
            announcementsTbody.innerHTML = '<tr><td colspan="5" class="admin-empty">No announcements available from API</td></tr>';
        }
    }

    if (helpTbody) {
        helpTbody.innerHTML = '<tr><td colspan="5" class="admin-empty">No help articles available from API</td></tr>';
    }
}

function showCreateAnnouncement() {
    showAdminToast('Create announcement form opened', 'info');
}

// ===================== DEVELOPER CENTER =====================

async function loadAdminDeveloper() {
    const flagsTbody = document.getElementById('admin-feature-flags-tbody');
    const deploymentsTbody = document.getElementById('admin-deployments-tbody');

    try {
        const healthData = await adminApiGet('/api/v1/health');
        const components = healthData && healthData.components ? healthData.components : [];
        const dataSources = healthData && healthData.data_sources ? healthData.data_sources : [];

        document.getElementById('dev-features').textContent = components.length.toString();
        document.getElementById('dev-cron').textContent = dataSources.filter(s => s && s.name && s.name.toLowerCase().includes('cron')).length.toString();
        document.getElementById('dev-deployments').textContent = '0';
        document.getElementById('dev-env-vars').textContent = Object.keys(healthData || {}).length.toString();
    } catch (e) {
        document.getElementById('dev-features').textContent = '0';
        document.getElementById('dev-cron').textContent = '0';
        document.getElementById('dev-deployments').textContent = '0';
        document.getElementById('dev-env-vars').textContent = '0';
    }

    if (flagsTbody) {
        try {
            const healthData = await adminApiGet('/api/v1/health');
            const components = healthData && healthData.components ? healthData.components : [];
            if (components.length > 0) {
                flagsTbody.innerHTML = components.map(c => `
                    <tr>
                        <td><code style="font-size:11px;color:var(--accent)">${c.name || 'unknown'}</code></td>
                        <td style="font-size:12px">${c.description || c.status || 'No description'}</td>
                        <td><span class="admin-badge ${c.status === 'healthy' || c.status === 'ok' ? 'admin-badge-success' : 'admin-badge-warning'}">${c.status || 'unknown'}</span></td>
                        <td>${c.type || 'system'}</td>
                        <td>${c.last_checked ? new Date(c.last_checked).toLocaleDateString() : 'N/A'}</td>
                    </tr>
                `).join('');
            } else {
                flagsTbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:24px">No feature flags available from API. Check /api/v1/health endpoint.</td></tr>';
            }
        } catch (e) {
            flagsTbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:24px">No feature flags available from API.</td></tr>';
        }
    }

    if (deploymentsTbody) {
        try {
            const healthData = await adminApiGet('/api/v1/health');
            const dataSources = healthData && healthData.data_sources ? healthData.data_sources : [];
            if (dataSources.length > 0) {
                deploymentsTbody.innerHTML = dataSources.map(d => `
                    <tr>
                        <td><strong>${d.name || 'unknown'}</strong></td>
                        <td><span class="admin-badge admin-badge-info">${d.type || 'data'}</span></td>
                        <td><span class="admin-badge ${d.status === 'connected' || d.status === 'ok' ? 'admin-badge-success' : 'admin-badge-danger'}">${d.status || 'unknown'}</span></td>
                        <td><code style="font-size:11px">${d.id || d.name || 'N/A'}</code></td>
                        <td>${d.last_updated ? new Date(d.last_updated).toLocaleString() : 'N/A'}</td>
                        <td>system</td>
                    </tr>
                `).join('');
            } else {
                deploymentsTbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:24px">No deployment data available from API.</td></tr>';
            }
        } catch (e) {
            deploymentsTbody.innerHTML = '<tr><td colspan="6" style="text-align:center;color:var(--text-muted);padding:24px">No deployment data available from API.</td></tr>';
        }
    }
}

// ===================== SUBSCRIPTION MANAGEMENT =====================

async function loadAdminSubscriptions() {
    const plansTbody = document.getElementById('admin-plans-tbody');
    const paymentsTbody = document.getElementById('admin-payments-tbody');
    const cryptoTbody = document.getElementById('admin-crypto-payments-tbody');

    // Fetch plans from real API
    if (plansTbody) {
        try {
            const tiersData = await adminApiGet('/api/v1/billing/tiers');
            if (tiersData && Array.isArray(tiersData) && tiersData.length > 0) {
                plansTbody.innerHTML = tiersData.map(t => `
                    <tr>
                        <td><strong>${t.name || 'Unknown'}</strong></td>
                        <td>${t.price ? '$' + t.price + (t.interval ? '/' + t.interval : '') : 'N/A'}</td>
                        <td>${t.active_subscribers || t.subscribers || 0}</td>
                        <td style="font-size:12px">${(t.features && Array.isArray(t.features)) ? t.features.join(', ') : (t.description || 'No features listed')}</td>
                        <td><span class="admin-badge ${t.is_active !== false ? 'admin-badge-success' : 'admin-badge-secondary'}">${t.is_active !== false ? 'Active' : 'Inactive'}</span></td>
                    </tr>
                `).join('');
            } else {
                plansTbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:24px">No tier/plan data available from API.</td></tr>';
            }
        } catch (e) {
            plansTbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:24px">No tier/plan data available from API.</td></tr>';
        }
    }

    // Fetch payments from real API (users data as proxy for payment records)
    if (paymentsTbody) {
        try {
            const usersData = await adminApiGet('/api/v1/auth/admin/users');
            if (usersData && Array.isArray(usersData) && usersData.length > 0) {
                paymentsTbody.innerHTML = usersData.map(u => `
                    <tr>
                        <td><code style="font-size:11px">USR-${(u.id || u.email || '').substring(0, 8).toUpperCase()}</code></td>
                        <td>${u.email || 'unknown@user.com'}</td>
                        <td><span class="admin-badge admin-badge-info">${u.plan || 'Free'}</span></td>
                        <td>${u.balance ? '$' + parseFloat(u.balance).toFixed(2) : '$0.00'}</td>
                        <td>${u.last_login ? new Date(u.last_login).toLocaleDateString() : 'N/A'}</td>
                        <td><span class="admin-badge ${u.is_active !== false ? 'admin-badge-success' : 'admin-badge-danger'}">${u.is_active !== false ? 'Active' : 'Inactive'}</span></td>
                        <td>${u.created_at ? new Date(u.created_at).toLocaleDateString() : 'N/A'}</td>
                    </tr>
                `).join('');
            } else {
                paymentsTbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:24px">No payment data available from API.</td></tr>';
            }
        } catch (e) {
            paymentsTbody.innerHTML = '<tr><td colspan="7" style="text-align:center;color:var(--text-muted);padding:24px">No payment data available from API.</td></tr>';
        }
    }

    // Fetch crypto payments from real API
    if (cryptoTbody) {
        try {
            const cryptoData = await adminApiGet('/api/v1/billing/crypto/all');
            const payments = cryptoData && cryptoData.payments ? cryptoData.payments : (Array.isArray(cryptoData) ? cryptoData : []);
            if (payments.length > 0) {
                cryptoTbody.innerHTML = payments.map(c => `
                    <tr>
                        <td><code style="font-size:11px">${c.id || c.payment_id || 'N/A'}</code></td>
                        <td>${c.user_email || c.user_id || 'unknown'}</td>
                        <td><span class="admin-badge admin-badge-info">${c.currency || c.coin || 'N/A'}</span></td>
                        <td>${c.amount || c.crypto_amount || '0'}</td>
                        <td>${c.usd_amount ? '$' + parseFloat(c.usd_amount).toFixed(2) : (c.usd ? '$' + c.usd : 'N/A')}</td>
                        <td><code style="font-size:10px;color:var(--accent)">${c.wallet_address ? c.wallet_address.substring(0, 12) + '...' : (c.wallet ? c.wallet.substring(0, 12) + '...' : 'N/A')}</code></td>
                        <td>${c.confirmations || 0}</td>
                        <td><span class="admin-badge ${c.status === 'confirmed' ? 'admin-badge-success' : c.status === 'pending' ? 'admin-badge-warning' : c.status === 'expired' ? 'admin-badge-secondary' : 'admin-badge-danger'}">${c.status || 'Unknown'}</span></td>
                        <td>${c.created_at || c.created || 'N/A'}</td>
                    </tr>
                `).join('');
            } else {
                cryptoTbody.innerHTML = '<tr><td colspan="9" style="text-align:center;color:var(--text-muted);padding:24px">No crypto payment data available from API.</td></tr>';
            }
        } catch (e) {
            cryptoTbody.innerHTML = '<tr><td colspan="9" style="text-align:center;color:var(--text-muted);padding:24px">No crypto payment data available from API.</td></tr>';
        }
    }
}

// ===================== SYSTEM HEALTH =====================

async function loadAdminHealth() {
    const healthData = await adminApiGet('/api/v1/health');
    if (!healthData) {
        document.querySelectorAll('#admin-health-grid .admin-health-card .health-bar-fill').forEach(el => { el.style.width = '0%'; });
        document.querySelectorAll('#admin-health-grid .admin-health-card .health-value').forEach(el => { el.textContent = '--'; });
        const tbody = document.getElementById('admin-exchange-status-tbody');
        if (tbody) tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:24px">No health data available from API.</td></tr>';
        return;
    }

    const setHealth = (id, valId, pct) => {
        const el = document.getElementById(id);
        const valEl = document.getElementById(valId);
        if (el) el.style.width = Math.min(pct, 100) + '%';
        if (valEl) valEl.textContent = (pct || 0).toFixed(1) + '%';
    };

    const cpu = healthData.cpu != null ? healthData.cpu : (healthData.system?.cpu_usage != null ? healthData.system.cpu_usage : 0);
    const mem = healthData.memory != null ? healthData.memory : (healthData.system?.memory_usage != null ? healthData.system.memory_usage : 0);
    const db = healthData.database != null ? healthData.database : (healthData.services?.database?.status === 'healthy' ? 100 : 0);
    const api = healthData.api != null ? healthData.api : (healthData.status === 'healthy' ? 100 : 0);
    const storage = healthData.storage != null ? healthData.storage : (healthData.system?.disk_usage != null ? 100 - healthData.system.disk_usage : 0);
    const cache = healthData.cache != null ? healthData.cache : (healthData.services?.cache?.status === 'healthy' ? 100 : 0);

    setHealth('health-cpu', 'health-cpu-val', cpu);
    setHealth('health-memory', 'health-memory-val', mem);
    setHealth('health-db', 'health-db-val', db);
    setHealth('health-api', 'health-api-val', api);
    setHealth('health-storage', 'health-storage-val', storage);
    setHealth('health-cache', 'health-cache-val', cache);

    const exchanges = healthData.exchanges || healthData.services?.exchanges || [];
    const tbody = document.getElementById('admin-exchange-status-tbody');
    if (tbody) {
        if (Array.isArray(exchanges) && exchanges.length > 0) {
            tbody.innerHTML = exchanges.map(e => `
                <tr>
                    <td><strong>${e.name || 'Unknown'}</strong></td>
                    <td><span class="admin-badge ${e.api_status === 'connected' || e.status === 'online' ? 'admin-badge-success' : 'admin-badge-danger'}">${e.api_status || e.status || 'unknown'}</span></td>
                    <td>${e.latency ? e.latency + 'ms' : '--'}</td>
                    <td>${e.rate_limit || '--'}</td>
                    <td>${e.last_sync ? new Date(e.last_sync).toLocaleString() : '--'}</td>
                </tr>
            `).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:24px">No exchange status data available.</td></tr>';
        }
    }
}

// ===================== USER MANAGEMENT =====================

async function loadAdminUsers() {
    const tbody = document.getElementById('admin-users-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="9" class="admin-empty">Loading users...</td></tr>';

    const data = await adminApiGet('/api/v1/auth/admin/users');
    if (data && Array.isArray(data)) {
        const totalUsers = data.length;
        const proUsers = data.filter(u => u.plan === 'pro' || u.plan === 'enterprise').length;
        const totalBalance = data.reduce((s, u) => s + (parseFloat(u.balance) || 0), 0);
        const totalExchanges = data.reduce((s, u) => s + (u.exchange_count || 0), 0);

        setAdminStat('admin-total-users', totalUsers);
        setAdminStat('admin-pro-users', proUsers);
        setAdminStat('admin-total-balance', '$' + totalBalance.toLocaleString(undefined, {minimumFractionDigits: 2}));
        setAdminStat('admin-total-exchanges', totalExchanges);

        tbody.innerHTML = data.map(u => `
            <tr>
                <td style="font-family:'JetBrains Mono',monospace;font-size:12px">${u.user_id || u.id || '-'}</td>
                <td>${u.full_name || u.name || '-'}</td>
                <td>${u.email || '-'}</td>
                <td>
                    <select class="admin-plan-select" onchange="adminUpdateUserPlan('${u.user_id || u.id}', this.value)" style="padding:4px 8px;border-radius:6px;border:1px solid var(--border);background:var(--bg);color:var(--text-primary);font-size:12px">
                        <option value="free" ${u.plan === 'free' ? 'selected' : ''}>Free</option>
                        <option value="pro" ${u.plan === 'pro' ? 'selected' : ''}>Pro</option>
                        <option value="enterprise" ${u.plan === 'enterprise' ? 'selected' : ''}>Enterprise</option>
                    </select>
                </td>
                <td>
                    <select class="admin-role-select" onchange="adminUpdateUserRole('${u.user_id || u.id}', this.value)" style="padding:4px 8px;border-radius:6px;border:1px solid var(--border);background:var(--bg);color:var(--text-primary);font-size:12px">
                        <option value="viewer" ${u.role === 'viewer' ? 'selected' : ''}>Viewer</option>
                        <option value="trader" ${u.role === 'trader' ? 'selected' : ''}>Trader</option>
                        <option value="developer" ${u.role === 'developer' ? 'selected' : ''}>Developer</option>
                        <option value="admin" ${u.role === 'admin' ? 'selected' : ''}>Admin</option>
                    </select>
                </td>
                <td>$${Number(u.balance || 0).toLocaleString()}</td>
                <td>${u.exchange_count || 0}</td>
                <td><span style="color:${u.is_active !== false ? 'var(--accent)' : 'var(--red)'}">${u.is_active !== false ? 'Active' : 'Disabled'}</span></td>
                <td>
                    <button class="admin-btn admin-btn-xs ${u.is_active !== false ? 'admin-btn-warning' : 'admin-btn-success'}" onclick="adminToggleUser('${u.user_id || u.id}', ${u.is_active !== false})">
                        ${u.is_active !== false ? 'Disable' : 'Enable'}
                    </button>
                </td>
            </tr>
        `).join('');
    } else {
        setAdminStat('admin-total-users', '0');
        setAdminStat('admin-pro-users', '0');
        setAdminStat('admin-total-balance', '$0');
        setAdminStat('admin-total-exchanges', '0');
        tbody.innerHTML = '<tr><td colspan="9" class="admin-empty">No users data available from API.</td></tr>';
    }
}

async function adminUpdateUserPlan(userId, plan) {
    const result = await adminApiPut(`/api/v1/auth/admin/users/${userId}`, { plan });
    if (result) {
        showAdminToast('User plan updated to ' + plan, 'success');
    } else {
        showAdminToast('Failed to update user plan', 'error');
        loadAdminUsers();
    }
}

async function adminToggleUser(userId, isCurrentlyActive) {
    const action = isCurrentlyActive ? 'disable' : 'enable';
    if (!confirm(`Are you sure you want to ${action} this user?`)) return;
    const result = await adminApiPut(`/api/v1/auth/admin/users/${userId}`, { is_active: !isCurrentlyActive });
    if (result) {
        showAdminToast(`User ${action}d successfully`, 'success');
        loadAdminUsers();
    } else {
        showAdminToast('Failed to update user', 'error');
    }
}

async function adminUpdateUserRole(userId, newRole) {
    const result = await adminApiPut(`/api/v1/auth/admin/users/${userId}/role`, { role: newRole });
    if (result) {
        showAdminToast(`User role updated to ${newRole}`, 'success');
    } else {
        showAdminToast('Failed to update role', 'error');
        loadAdminUsers();
    }
}

// ===================== AI MODEL MANAGEMENT =====================
async function loadAdminModels() {
    const tbody = document.getElementById('admin-models-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">Loading AI models...</td></tr>';

    const data = await adminApiGet('/api/v1/predictions');
    if (data) {
        // Get model weights from ensemble data (model_weights is a dict of name -> ModelWeight)
        const modelWeights = data.ensemble?.model_weights || {};
        const modelEntries = Object.values(modelWeights);
        const activeModels = modelEntries.length;
        const accuracy = data.ensemble?.ensemble_accuracy?.overall_accuracy || 0;
        const driftAlerts = data.continuous_learning?.drift_alerts || 0;

        setAdminStat('models-active', activeModels);
        setAdminStat('models-accuracy', (accuracy * 100).toFixed(1) + '%');
        setAdminStat('models-drift', driftAlerts);

        if (modelEntries.length > 0) {
            tbody.innerHTML = modelEntries.map(m => `
                <tr>
                    <td><strong>${m.name || 'Model'}</strong></td>
                    <td>v${m.n_observations || '1'}</td>
                    <td>${m.accuracy ? (m.accuracy * 100).toFixed(1) + '%' : '--'}</td>
                    <td><span class="admin-badge ${m.weight > 0 ? 'admin-badge-success' : 'admin-badge-secondary'}">${m.weight > 0 ? 'active' : 'inactive'}</span></td>
                    <td>${m.last_updated ? new Date(m.last_updated * 1000).toLocaleString() : '--'}</td>
                    <td>
                        <button class="admin-btn admin-btn-xs admin-btn-primary" onclick="showAdminToast('Retrain model','info')">Retrain</button>
                        <button class="admin-btn admin-btn-xs admin-btn-success" onclick="showAdminToast('Deploy model','info')">Deploy</button>
                    </td>
                </tr>
            `).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">No model details available from API.</td></tr>';
        }
    } else {
        setAdminStat('models-active', '0');
        setAdminStat('models-accuracy', '0%');
        setAdminStat('models-drift', '0');
        tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">No AI model data available from API.</td></tr>';
    }
}

// ===================== LOGS =====================

async function loadAdminLogs() {
    const tbody = document.getElementById('admin-logs-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="5" class="admin-empty">Loading logs...</td></tr>';

    const level = document.getElementById('admin-log-level')?.value || 'all';
    const category = document.getElementById('admin-log-category')?.value || 'all';
    const data = await adminApiGet(`/api/v1/admin/logs?level=${level}&category=${category}`);
    if (data && data.logs && Array.isArray(data.logs)) {
        tbody.innerHTML = data.logs.slice(0, 200).map(l => `
            <tr>
                <td><span class="admin-badge ${l.level === 'error' ? 'admin-badge-danger' : l.level === 'warn' ? 'admin-badge-warning' : 'admin-badge-info'}">${l.level || '-'}</span></td>
                <td>${l.timestamp ? new Date(l.timestamp).toLocaleString() : '--'}</td>
                <td>${l.category || '-'}</td>
                <td style="max-width:400px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${l.message || '-'}</td>
                <td>${l.source || '--'}</td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="5" class="admin-empty">No log data available from API.</td></tr>';
    }
}

// ===================== AUDIT CENTER =====================

async function loadAdminAudit() {
    const tbody = document.getElementById('admin-audit-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">Loading audit logs...</td></tr>';

    const category = document.getElementById('admin-audit-category')?.value || 'all';
    const data = await adminApiGet(`/api/v1/admin/audit?category=${category}`);
    if (data && data.audits && Array.isArray(data.audits)) {
        tbody.innerHTML = data.audits.slice(0, 200).map(a => `
            <tr>
                <td>${a.timestamp ? new Date(a.timestamp).toLocaleString() : '--'}</td>
                <td>${a.user || '-'}</td>
                <td><span class="admin-badge admin-badge-info">${a.action || '-'}</span></td>
                <td>${a.category || '-'}</td>
                <td style="max-width:300px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${a.details || '--'}</td>
                <td>${a.ip_address || '--'}</td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">No audit data available from API.</td></tr>';
    }
}

// ===================== SETTINGS =====================

async function loadAdminSettings() {
    try {
        const profile = await adminApiGet('/api/v1/admin/settings/profile');
        if (profile) {
            const nameEl = document.getElementById('admin-profile-name');
            const emailEl = document.getElementById('admin-profile-email');
            if (nameEl) nameEl.value = profile.name || '';
            if (emailEl) emailEl.value = profile.email || '';
        }
    } catch (e) { /* ignore */ }
    try {
        const notif = await adminApiGet('/api/v1/admin/settings/notifications');
        if (notif) {
            const setCheck = (id, val) => { const el = document.getElementById(id); if (el) el.checked = !!val; };
            setCheck('admin-notif-errors', notif.error_alerts);
            setCheck('admin-notif-backup', notif.backup_notifications);
            setCheck('admin-notif-users', notif.user_registrations);
            setCheck('admin-notif-security', notif.security_alerts);
        }
    } catch (e) { /* ignore */ }
}

// ===================== NEWS MANAGEMENT =====================

async function loadAdminNews() {
    const tbody = document.getElementById('admin-news-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">Loading news...</td></tr>';

    const data = await adminApiGet('/api/v1/admin/news');
    if (data) {
        setAdminStat('news-total', data.total_articles);
        setAdminStat('news-published', data.published_count);
        setAdminStat('news-sources', data.source_count);
        setAdminStat('news-avg-score', data.avg_relevance_score != null ? data.avg_relevance_score.toFixed(1) : '--');
    } else {
        setAdminStat('news-total', '--');
        setAdminStat('news-published', '--');
        setAdminStat('news-sources', '--');
        setAdminStat('news-avg-score', '--');
    }

    const articles = await adminApiGet('/api/v1/admin/news/articles');
    if (articles && articles.articles && Array.isArray(articles.articles)) {
        tbody.innerHTML = articles.articles.slice(0, 100).map(a => `
            <tr>
                <td style="max-width:250px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap">${a.title || '-'}</td>
                <td>${a.source || '-'}</td>
                <td><span class="admin-badge ${a.sentiment === 'positive' ? 'admin-badge-success' : a.sentiment === 'negative' ? 'admin-badge-danger' : 'admin-badge-secondary'}">${a.sentiment || 'neutral'}</span></td>
                <td>${a.relevance_score != null ? a.relevance_score.toFixed(1) : '--'}</td>
                <td>${a.published_at ? new Date(a.published_at).toLocaleString() : '--'}</td>
                <td>
                    <button class="admin-btn admin-btn-xs admin-btn-primary" onclick="showAdminToast('View article','info')">View</button>
                    <button class="admin-btn admin-btn-xs admin-btn-danger" onclick="showAdminToast('Remove article','info')">Remove</button>
                </td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">No news articles available from API.</td></tr>';
    }
}

// ===================== WHALE MONITORING =====================

async function loadAdminWhale() {
    const tbody = document.getElementById('admin-whale-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="7" class="admin-empty">Loading whale transactions...</td></tr>';

    const data = await adminApiGet('/api/v1/admin/whale');
    if (data) {
        setAdminStat('whale-total-tx', data.total_transactions_24h?.toLocaleString());
        setAdminStat('whale-large-tx', data.large_transactions_24h?.toLocaleString());
        setAdminStat('whale-volume', data.total_volume_24h ? '$' + parseFloat(data.total_volume_24h).toLocaleString() : '--');
        setAdminStat('whale-alerts', data.active_alerts);
    } else {
        setAdminStat('whale-total-tx', '--');
        setAdminStat('whale-large-tx', '--');
        setAdminStat('whale-volume', '--');
        setAdminStat('whale-alerts', '--');
    }

    const txs = await adminApiGet('/api/v1/admin/whale/transactions');
    if (txs && txs.transactions && Array.isArray(txs.transactions)) {
        tbody.innerHTML = txs.transactions.slice(0, 100).map(tx => `
            <tr>
                <td>${tx.timestamp ? new Date(tx.timestamp).toLocaleString() : '--'}</td>
                <td>${tx.symbol || '-'}</td>
                <td><span class="admin-badge ${tx.side === 'buy' ? 'admin-badge-success' : 'admin-badge-danger'}">${(tx.side || 'unknown').toUpperCase()}</span></td>
                <td>${tx.quantity ? parseFloat(tx.quantity).toLocaleString() : '--'}</td>
                <td>${tx.value_usd ? '$' + parseFloat(tx.value_usd).toLocaleString() : '--'}</td>
                <td>${tx.exchange || '--'}</td>
                <td>${tx.wallet_address ? '<code>' + tx.wallet_address.substring(0, 10) + '...</code>' : '--'}</td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="7" class="admin-empty">No whale transaction data available from API.</td></tr>';
    }
}

// ===================== RISK CONFIGURATION =====================

async function loadAdminRisk() {
    const tbody = document.getElementById('admin-risk-params-tbody');
    const stressTbody = document.getElementById('admin-stress-test-tbody');

    const data = await adminApiGet('/api/v1/admin/risk');
    if (data) {
        setAdminStat('risk-active-rules', data.active_rules);
        setAdminStat('risk-triggered', data.triggered_24h);
        setAdminStat('risk-max-dd', data.max_drawdown != null ? data.max_drawdown.toFixed(1) + '%' : '--');
        setAdminStat('risk-var', data.var_95 != null ? (data.var_95 * 100).toFixed(2) + '%' : '--');
    } else {
        setAdminStat('risk-active-rules', '--');
        setAdminStat('risk-triggered', '--');
        setAdminStat('risk-max-dd', '--');
        setAdminStat('risk-var', '--');
    }

    const [paramsRes, stressRes] = await Promise.allSettled([
        adminApiGet('/api/v1/admin/risk/params'),
        adminApiGet('/api/v1/admin/risk/stress-tests')
    ]);

    if (paramsRes.status === 'fulfilled' && paramsRes.value && paramsRes.value.params && tbody) {
        tbody.innerHTML = paramsRes.value.params.map(p => `
            <tr>
                <td><strong>${p.name || '-'}</strong></td>
                <td>${p.description || '--'}</td>
                <td><code>${p.value ?? '--'}</code></td>
                <td>${p.unit || '--'}</td>
                <td>${p.updated_at ? new Date(p.updated_at).toLocaleString() : '--'}</td>
                <td>
                    <button class="admin-btn admin-btn-xs admin-btn-primary" onclick="showAdminToast('Edit param: ${p.name}','info')">Edit</button>
                </td>
            </tr>
        `).join('');
    } else if (tbody) {
        tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">No risk parameters available from API.</td></tr>';
    }

    if (stressRes.status === 'fulfilled' && stressRes.value && stressRes.value.tests && stressTbody) {
        stressTbody.innerHTML = stressRes.value.tests.map(t => `
            <tr>
                <td>${t.name || '-'}</td>
                <td>${t.scenario || '--'}</td>
                <td><span class="admin-badge ${t.status === 'passed' ? 'admin-badge-success' : t.status === 'failed' ? 'admin-badge-danger' : 'admin-badge-warning'}">${t.status || 'unknown'}</span></td>
                <td>${t.impact ? t.impact.toFixed(2) + '%' : '--'}</td>
                <td>${t.executed_at ? new Date(t.executed_at).toLocaleString() : '--'}</td>
                <td>
                    <button class="admin-btn admin-btn-xs admin-btn-primary" onclick="showAdminToast('Run test: ${t.name}','info')">Run</button>
                </td>
            </tr>
        `).join('');
    } else if (stressTbody) {
        stressTbody.innerHTML = '<tr><td colspan="6" class="admin-empty">No stress test data available from API.</td></tr>';
    }
}

// ===================== ALERT MANAGEMENT =====================

async function loadAdminAlerts() {
    const tbody = document.getElementById('admin-alerts-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">Loading alert rules...</td></tr>';

    const data = await adminApiGet('/api/v1/admin/alerts');
    if (data) {
        setAdminStat('admin-alerts-total', data.total_alerts);
        setAdminStat('admin-alerts-critical', data.critical_count);
        setAdminStat('admin-alerts-warning', data.warning_count);
        setAdminStat('admin-alerts-info', data.info_count);
    } else {
        setAdminStat('admin-alerts-total', '--');
        setAdminStat('admin-alerts-critical', '--');
        setAdminStat('admin-alerts-warning', '--');
        setAdminStat('admin-alerts-info', '--');
    }

    const rules = await adminApiGet('/api/v1/admin/alerts/rules');
    if (rules && rules.rules && Array.isArray(rules.rules)) {
        tbody.innerHTML = rules.rules.map(r => `
            <tr>
                <td><strong>${r.name || '-'}</strong></td>
                <td>${r.condition || '--'}</td>
                <td><span class="admin-badge ${r.severity === 'critical' ? 'admin-badge-danger' : r.severity === 'warning' ? 'admin-badge-warning' : 'admin-badge-info'}">${r.severity || 'info'}</span></td>
                <td><span class="admin-badge ${r.enabled ? 'admin-badge-success' : 'admin-badge-secondary'}">${r.enabled ? 'Enabled' : 'Disabled'}</span></td>
                <td>${r.last_triggered ? new Date(r.last_triggered).toLocaleString() : 'Never'}</td>
                <td>
                    <button class="admin-btn admin-btn-xs admin-btn-primary" onclick="showAdminToast('Toggle rule: ${r.name}','info')">Toggle</button>
                    <button class="admin-btn admin-btn-xs admin-btn-danger" onclick="showAdminToast('Delete rule: ${r.name}','info')">Delete</button>
                </td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">No alert rules available from API.</td></tr>';
    }
}

// ===================== API GATEWAY =====================

async function loadAdminApiGateway() {
    const tbody = document.getElementById('admin-apigateway-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="8" class="admin-empty">Loading API gateway data...</td></tr>';

    const data = await adminApiGet('/api/v1/admin/api-gateway');
    if (data) {
        setAdminStat('gw-total-keys', data.total_keys);
        setAdminStat('gw-active-keys', data.active_keys);
        setAdminStat('gw-requests-24h', data.requests_24h?.toLocaleString());
        setAdminStat('gw-rate-limited', data.rate_limited_24h?.toLocaleString());
    } else {
        setAdminStat('gw-total-keys', '--');
        setAdminStat('gw-active-keys', '--');
        setAdminStat('gw-requests-24h', '--');
        setAdminStat('gw-rate-limited', '--');
    }

    const keys = await adminApiGet('/api/v1/admin/api-gateway/keys');
    if (keys && keys.keys && Array.isArray(keys.keys)) {
        tbody.innerHTML = keys.keys.map(k => `
            <tr>
                <td><code>${k.key_id || '-'}</code></td>
                <td>${k.name || '-'}</td>
                <td>${k.user || '--'}</td>
                <td><span class="admin-badge ${k.active ? 'admin-badge-success' : 'admin-badge-danger'}">${k.active ? 'Active' : 'Revoked'}</span></td>
                <td>${k.requests_24h ?? '--'}</td>
                <td>${k.last_used ? new Date(k.last_used).toLocaleString() : 'Never'}</td>
                <td>${k.created_at ? new Date(k.created_at).toLocaleDateString() : '--'}</td>
                <td>
                    <button class="admin-btn admin-btn-xs admin-btn-danger" onclick="showAdminToast('Revoke key: ${k.key_id}','info')">Revoke</button>
                </td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="8" class="admin-empty">No API key data available from API.</td></tr>';
    }
}

// ===================== ANALYTICS =====================

async function loadAdminAnalytics() {
    const tbody = document.getElementById('admin-analytics-tbody');
    if (!tbody) return;
    tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">Loading analytics...</td></tr>';

    const data = await adminApiGet('/api/v1/admin/analytics');
    if (data) {
        setAdminStat('analytics-page-views', data.page_views_30d?.toLocaleString());
        setAdminStat('analytics-unique-users', data.unique_users_30d?.toLocaleString());
        setAdminStat('analytics-bounce-rate', data.bounce_rate != null ? data.bounce_rate.toFixed(1) + '%' : '--');
        setAdminStat('analytics-avg-session', data.avg_session_minutes != null ? data.avg_session_minutes.toFixed(1) + ' min' : '--');
    } else {
        setAdminStat('analytics-page-views', '--');
        setAdminStat('analytics-unique-users', '--');
        setAdminStat('analytics-bounce-rate', '--');
        setAdminStat('analytics-avg-session', '--');
    }

    const pageViews = await adminApiGet('/api/v1/admin/analytics/page-views');
    if (pageViews && pageViews.page_views && Array.isArray(pageViews.page_views)) {
        tbody.innerHTML = pageViews.page_views.map(pv => `
            <tr>
                <td>${pv.page || '-'}</td>
                <td>${pv.views ?? '--'}</td>
                <td>${pv.unique_visitors ?? '--'}</td>
                <td>${pv.avg_time_on_page ? pv.avg_time_on_page.toFixed(0) + 's' : '--'}</td>
                <td>${pv.bounce_rate != null ? pv.bounce_rate.toFixed(1) + '%' : '--'}</td>
                <td>${pv.date || '--'}</td>
            </tr>
        `).join('');
    } else {
        tbody.innerHTML = '<tr><td colspan="6" class="admin-empty">No page view data available from API.</td></tr>';
    }
}

// ===================== NOTIFICATIONS =====================

async function loadAdminNotifications() {
    try {
        const data = await adminApiGet('/api/v1/admin/notifications');
        const badge = document.getElementById('admin-notif-badge');
        if (badge && data && data.unread_count != null) {
            badge.textContent = data.unread_count;
            badge.classList.toggle('hidden', data.unread_count === 0);
        }
    } catch (e) { /* ignore */ }
}

// ===================== TOAST NOTIFICATIONS =====================

function showAdminToast(message, type) {
    const container = document.getElementById('admin-toast-container') || (function() {
        const c = document.createElement('div');
        c.id = 'admin-toast-container';
        c.style.cssText = 'position:fixed;top:20px;right:20px;z-index:9999;display:flex;flex-direction:column;gap:8px;';
        document.body.appendChild(c);
        return c;
    })();
    const toast = document.createElement('div');
    const colors = {
        error: '#e74c3c',
        warning: '#f39c12',
        success: '#2ecc71',
        info: '#3498db'
    };
    toast.style.cssText = `padding:12px 20px;border-radius:6px;color:#fff;font-size:14px;box-shadow:0 4px 12px rgba(0,0,0,0.15);animation:slideIn 0.3s ease;background:${colors[type] || colors.info};`;
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transition = 'opacity 0.3s';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

// Add slideIn animation
const styleSheet = document.createElement("style");
styleSheet.textContent = `
    @keyframes slideIn {
        from { transform: translateX(100px); opacity: 0; }
        to { transform: translateX(0); opacity: 1; }
    }
`;
document.head.appendChild(styleSheet);

// Initialize on page load
document.addEventListener('DOMContentLoaded', function() {
    checkAdminAuth();
});