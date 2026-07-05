// @ts-nocheck
/* ============================================================
   QuantBot Pro — Application Logic
   ============================================================ */

let accessToken = localStorage.getItem('quantbot_token') || null;
let currentTab = 'overview';

// ============================================================
// LANDING PAGE
// ============================================================


function hideLogin() {
    document.getElementById('login-overlay').classList.add('hidden');
}

function toggleMobileMenu() {
    const links = document.querySelector('.nav-links');
    links.style.display = links.style.display === 'flex' ? 'none' : 'flex';
}

function scrollToSection(id) {
    document.getElementById(id).scrollIntoView({ behavior: 'smooth' });
}

// ============================================================
// AUTHENTICATION
// ============================================================

async function handleLogin(event) {
    event.preventDefault();
    const email = document.getElementById('login-email').value;
    const password = document.getElementById('login-password').value;
    const btn = document.getElementById('login-btn');
    const errorEl = document.getElementById('login-error');

    btn.querySelector('.btn-text').classList.add('hidden');
    btn.querySelector('.btn-loader').classList.remove('hidden');
    btn.disabled = true;
    errorEl.classList.add('hidden');

    try {
        const response = await fetch('/api/v1/auth/login/email', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ email, password })
        });

        if (!response.ok) {
            const data = await response.json();
            throw new Error(data.detail || 'Login failed');
        }

        const data = await response.json();

        // Check if 2FA is required
        if (data.token_type === '2fa_required') {
            window._2faTempToken = data.temp_token;
            document.getElementById('login-form-container').classList.add('hidden');
            document.getElementById('apikey-login-container').classList.add('hidden');
            document.getElementById('register-container').classList.add('hidden');
            document.getElementById('2fa-login-container').classList.remove('hidden');
            btn.querySelector('.btn-text').classList.remove('hidden');
            btn.querySelector('.btn-loader').classList.add('hidden');
            btn.disabled = false;
            showNotification('2FA code required. Enter the code from your authenticator app.', 'info');
            return;
        }

        accessToken = data.access_token;
        localStorage.setItem('quantbot_token', accessToken);
        hideLogin();
        showDashboard();
        // Connect WebSocket for real-time updates
        connectWebSocket();
    } catch (err) {
        errorEl.querySelector('span').textContent = err.message;
        errorEl.classList.remove('hidden');
    } finally {
        btn.querySelector('.btn-text').classList.remove('hidden');
        btn.querySelector('.btn-loader').classList.add('hidden');
        btn.disabled = false;
    }
}

function handleLogout() {
    disconnectWebSocket();
    // Revoke refresh token on logout
    var rt = localStorage.getItem('refreshToken');
    if (rt) {
        fetch('/api/v1/auth/logout', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ refresh_token: rt })
        }).catch(function() {});
    }
    accessToken = null;
    refreshToken = null;
    localStorage.removeItem('quantbot_token');
    localStorage.removeItem('accessToken');
    localStorage.removeItem('refreshToken');
    document.getElementById('dashboard').classList.add('hidden');
    document.getElementById('landing-page').classList.remove('hidden');
    document.getElementById('user-menu').classList.add('hidden');
}

// ============================================================
// API HELPERS
// ============================================================

async function apiGet(path) {
    const response = await fetch(path, {
        headers: { 'Authorization': `Bearer ${accessToken}` }
    });
    if (response.status === 401) {
        // Only logout on auth endpoints, not on engine/other 401s
        if (path.startsWith('/api/v1/auth/') || path.startsWith('/api/v1/')) {
            // Check if this is a non-auth endpoint that happens to return 401
            if (path.startsWith('/api/v1/engine/') || path.startsWith('/api/v1/execution/')) {
                throw new Error(`Access denied: ${path}`);
            }
        }
        handleLogout();
        showLogin();
        throw new Error('Session expired');
    }
    if (!response.ok) {
        throw new Error(`API error: ${response.status} ${response.statusText}`);
    }
    const contentType = response.headers.get('content-type');
    if (contentType && contentType.includes('application/json')) {
        return response.json();
    }
    throw new Error(`Non-JSON response from ${path}`);
}

async function apiPost(path, body) {
    const response = await fetch(path, {
        method: 'POST',
        headers: {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${accessToken}`
        },
        body: JSON.stringify(body)
    });
    if (response.status === 401) {
        handleLogout();
        showLogin();
        throw new Error('Session expired');
    }
    return response.json();
}

async function apiPut(path, body) {
    const response = await fetch(path, {
        method: 'PUT',
        headers: {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${accessToken}`
        },
        body: JSON.stringify(body)
    });
    if (response.status === 401) {
        handleLogout();
        showLogin();
        throw new Error('Session expired');
    }
    return response.json();
}

async function apiDelete(path) {
    const response = await fetch(path, {
        method: 'DELETE',
        headers: {
            'Content-Type': 'application/json',
            'Authorization': `Bearer ${accessToken}`
        }
    });
    if (response.status === 401) {
        handleLogout();
        showLogin();
        throw new Error('Session expired');
    }
    return response.json();
}

// ============================================================
// WEBSOCKET CLIENT
// ============================================================

let wsClient = null;
let wsReconnectTimer = null;
let wsReconnectAttempts = 0;
const WS_MAX_RECONNECT_ATTEMPTS = 10;

function connectWebSocket() {
    if (wsClient && wsClient.readyState === WebSocket.OPEN) return;
    if (!accessToken) return;

    const protocol = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
    const host = window.location.host;
    const clientId = 'web_' + Date.now() + '_' + Math.random().toString(36).substr(2, 6);
    const url = `${protocol}//${host}/ws/${clientId}?token=${encodeURIComponent(accessToken)}`;

    try {
        wsClient = new WebSocket(url);
    } catch (err) {
        console.warn('WebSocket connection failed:', err);
        scheduleReconnect();
        return;
    }

    wsClient.onopen = function() {
        console.log('WebSocket connected');
        wsReconnectAttempts = 0;
        // Subscribe to all channels
        wsClient.send(JSON.stringify({
            type: 'subscribe',
            channels: ['portfolio', 'positions', 'alerts', 'risk', 'orders', 'market_prices', 'community', 'system', 'notifications']
        }));
    };

    wsClient.onmessage = function(event) {
        try {
            const msg = JSON.parse(event.data);
            handleWebSocketMessage(msg);
        } catch (err) {
            console.warn('WebSocket message parse error:', err);
        }
    };

    wsClient.onclose = function() {
        console.log('WebSocket disconnected');
        wsClient = null;
        scheduleReconnect();
    };

    wsClient.onerror = function(err) {
        console.warn('WebSocket error:', err);
    };
}

function scheduleReconnect() {
    if (wsReconnectTimer) {
        clearTimeout(wsReconnectTimer);
        wsReconnectTimer = null;
    }
    if (wsReconnectAttempts >= WS_MAX_RECONNECT_ATTEMPTS) {
        console.log('WebSocket max reconnect attempts reached');
        return;
    }
    // Exponential backoff: 1s, 2s, 4s, 8s, ... up to ~30s
    const delay = Math.min(1000 * Math.pow(2, wsReconnectAttempts), 30000);
    wsReconnectAttempts++;
    wsReconnectTimer = setTimeout(function() {
        if (accessToken) {
            connectWebSocket();
        }
    }, delay);
}

function disconnectWebSocket() {
    if (wsReconnectTimer) {
        clearTimeout(wsReconnectTimer);
        wsReconnectTimer = null;
    }
    wsReconnectAttempts = WS_MAX_RECONNECT_ATTEMPTS; // prevent reconnect
    if (wsClient) {
        try {
            wsClient.close();
        } catch (e) { /* ignore */ }
        wsClient = null;
    }
}

function handleWebSocketMessage(msg) {
    switch (msg.type) {
        case 'connected':
            console.log('WS connected as:', msg.client_id);
            break;

        case 'heartbeat':
            // Server keepalive — no action needed
            break;

        case 'portfolio_update':
            // Auto-refresh portfolio data if on portfolio tab
            if (currentTab === 'portfolio') {
                loadPortfolioData();
            }
            // Update overview status cards
            if (currentTab === 'overview') {
                loadAllStatuses();
            }
            break;

        case 'position_update':
            if (currentTab === 'positions' || currentTab === 'overview') {
                loadPositionsData();
            }
            break;

        case 'alert':
            showNotification(msg.data && msg.data.message ? msg.data.message : 'New alert received');
            if (currentTab === 'alerts') {
                loadAlertsData();
            }
            break;

        case 'risk_update':
            if (currentTab === 'risk' || currentTab === 'overview') {
                loadRiskData();
            }
            break;

        // === Phase 3: Expanded WebSocket Handlers ===

        case 'order_update':
            // Real-time order status changes (filled, cancelled, rejected)
            if (msg.data) {
                const order = msg.data;
                const action = order.status === 'filled' ? 'filled' : order.status === 'cancelled' ? 'cancelled' : 'updated';
                showNotification('Order ' + action + ': ' + (order.symbol || '') + ' ' + (order.side || '') + ' qty:' + (order.quantity || order.qty || ''));
            }
            if (currentTab === 'orders' || currentTab === 'overview') {
                loadOrdersData();
            }
            break;

        case 'market_price':
            // Real-time price ticker updates for the chart and market overview
            if (msg.data && msg.data.symbol) {
                const price = msg.data.price;
                const symbol = msg.data.symbol;
                // Update market overview bar if visible
                const priceEl = document.getElementById('mp-' + symbol);
                if (priceEl) {
                    priceEl.textContent = price ? '$' + parseFloat(price).toFixed(2) : '--';
                }
                // Update chart in real-time if watching this symbol
                if (chart && currentChartSymbol === symbol) {
                    const candle = {
                        time: Math.floor((msg.data.timestamp || Date.now()) / 1000),
                        open: msg.data.open || price,
                        high: msg.data.high || price,
                        low: msg.data.low || price,
                        close: price,
                        volume: msg.data.volume || 0
                    };
                    if (candleSeries) candleSeries.update(candle);
                    if (volumeSeries) volumeSeries.update({ time: candle.time, value: candle.volume, color: candle.close >= candle.open ? '#26a69a' : '#ef5350' });
                    updatePriceDisplay(price, msg.data.open || price);
                }
            }
            break;

        case 'community_message':
            // New community chat message received in real-time
            if (msg.data) {
                const container = document.getElementById('community-messages');
                if (container) {
                    container.innerHTML += '<div class="community-msg"><div class="msg-header"><strong>' + (msg.data.author || 'Unknown') + '</strong><span class="msg-time">Just now</span></div><p>' + (msg.data.text || '') + '</p></div>';
                    container.scrollTop = container.scrollHeight;
                }
                // Flash notification for community messages when not on community tab
                if (currentTab !== 'community') {
                    showNotification('New message from ' + (msg.data.author || 'someone') + ' in community');
                }
            }
            break;

        case 'system_notification':
            // System-wide notifications (maintenance, updates, announcements)
            if (msg.data) {
                const title = msg.data.title || 'System Notification';
                const message = msg.data.message || '';
                const severity = msg.data.severity || 'info';
                showNotification(title + ': ' + message);
                // For critical system notifications, show a more prominent alert
                if (severity === 'critical' || severity === 'warning') {
                    const alertBanner = document.getElementById('system-alert-banner') || (function() {
                        const banner = document.createElement('div');
                        banner.id = 'system-alert-banner';
                        banner.style.cssText = 'position:fixed;top:0;left:0;right:0;z-index:10000;padding:12px 20px;text-align:center;font-weight:600;font-size:14px;cursor:pointer;';
                        banner.onclick = function() { this.remove(); };
                        document.body.insertBefore(banner, document.body.firstChild);
                        return banner;
                    })();
                    alertBanner.textContent = title + ': ' + message;
                    alertBanner.style.background = severity === 'critical' ? '#e74c3c' : '#f39c12';
                    alertBanner.style.color = '#fff';
                }
            }
            break;

        case 'order_status':
            // Specific order status updates (more granular than order_update)
            if (msg.data) {
                const orderId = msg.data.order_id || msg.data.id;
                const status = msg.data.status;
                const message = 'Order ' + (orderId || '') + ' ' + (status || 'updated');
                showNotification(message);
                if (currentTab === 'orders') {
                    loadOrdersData();
                }
            }
            break;

        case 'subscribed':
            console.log('Subscribed to channels:', msg.channels);
            break;

        case 'unsubscribed':
            console.log('Unsubscribed from channels:', msg.channels);
            break;

        default:
            console.log('Unknown WS message type:', msg.type);
    }
}

// ============================================================
// WebSocket Channel Subscription Helpers
// ============================================================

function subscribeChannel(channel) {
    if (wsClient && wsClient.readyState === WebSocket.OPEN) {
        wsClient.send(JSON.stringify({ type: 'subscribe', channels: [channel] }));
    } else {
        console.warn('WebSocket not connected, cannot subscribe to:', channel);
    }
}

function unsubscribeChannel(channel) {
    if (wsClient && wsClient.readyState === WebSocket.OPEN) {
        wsClient.send(JSON.stringify({ type: 'unsubscribe', channels: [channel] }));
    } else {
        console.warn('WebSocket not connected, cannot unsubscribe from:', channel);
    }
}

// ============================================================
// DASHBOARD
// ============================================================

function showDashboard() {
    document.getElementById('landing-page').classList.add('hidden');
    document.getElementById('dashboard').classList.remove('hidden');
    loadAllStatuses();
    loadOverviewData();
    loadProfile();
}

function toggleSidebar() {
    document.getElementById('dash-sidebar').classList.toggle('open');
}

function toggleUserMenu() {
    document.getElementById('user-menu').classList.toggle('hidden');
}


function showNotification(msg, type) {
    type = type || 'info';
    const toast = document.getElementById('toast');
    const toastMsg = document.getElementById('toast-message');
    if (!toast || !toastMsg) return;
    toastMsg.textContent = msg;
    // Remove existing type classes
    toast.classList.remove('toast-success', 'toast-error', 'toast-warning', 'toast-info');
    // Add type class for styling
    toast.classList.add('toast-' + type);
    toast.classList.remove('hidden');
    // Clear any existing timeout
    if (toast._hideTimer) clearTimeout(toast._hideTimer);
    toast._hideTimer = setTimeout(function() {
        toast.classList.add('hidden');
        toast._hideTimer = null;
    }, 4000);
}

// ============================================================
// Loading State Management
// ============================================================

function showLoading(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;
    // Check if loading overlay already exists
    if (container.querySelector('.loading-overlay')) return;
    const overlay = document.createElement('div');
    overlay.className = 'loading-overlay';
    overlay.innerHTML = '<div class="loading-spinner"><i class="fas fa-spinner fa-spin"></i></div>';
    overlay.style.cssText = 'position:absolute;top:0;left:0;right:0;bottom:0;background:rgba(0,0,0,0.3);display:flex;align-items:center;justify-content:center;z-index:100;border-radius:8px;';
    container.style.position = 'relative';
    container.appendChild(overlay);
}

function hideLoading(containerId) {
    const container = document.getElementById(containerId);
    if (!container) return;
    const overlay = container.querySelector('.loading-overlay');
    if (overlay) overlay.remove();
}

// ============================================================
// Error Display
// ============================================================

function showError(containerId, message) {
    const container = document.getElementById(containerId);
    if (!container) return;
    // Remove existing error
    const existing = container.querySelector('.error-display');
    if (existing) existing.remove();
    const errorDiv = document.createElement('div');
    errorDiv.className = 'error-display';
    errorDiv.style.cssText = 'padding:20px;text-align:center;color:var(--red,#e74c3c);background:rgba(231,76,60,0.1);border-radius:8px;margin:12px 0;';
    errorDiv.innerHTML = '<i class="fas fa-exclamation-triangle" style="font-size:24px;margin-bottom:8px;"></i><p style="margin:0;font-size:14px;">' + (message || 'An error occurred while loading data.') + '</p><button class="btn btn-sm btn-outline" style="margin-top:8px;" onclick="this.closest(\'.error-display\').remove()">Dismiss</button>';
    container.prepend(errorDiv);
}

// ============================================================
// Empty State Display
// ============================================================

function showEmptyState(containerId, message, icon) {
    const container = document.getElementById(containerId);
    if (!container) return;
    icon = icon || 'fa-inbox';
    container.innerHTML = '<tr><td colspan="99" class="table-empty" style="padding:40px;text-align:center;"><i class="fas ' + icon + '" style="font-size:32px;color:var(--text-muted,#888);margin-bottom:12px;display:block;"></i><p style="color:var(--text-muted,#888);margin:0;">' + (message || 'No data available') + '</p></td></tr>';
}

// ============================================================
// STATUS CHECKS
// ============================================================

async function loadAllStatuses() {
    const services = ['portfolio', 'positions', 'risk', 'control', 'alerts', 'whale', 'news', 'health', 'journal', 'calendar', 'webhooks', 'billing', 'public'];
    for (const service of services) {
        const card = document.querySelector(`.status-card[data-service="${service}"]`);
        if (!card) continue;
        const badge = card.querySelector('.status-badge');
        badge.textContent = 'Checking...';
        badge.className = 'status-badge checking';
    }

    const results = await Promise.allSettled([
        apiGet('/api/v1/portfolio').then(() => ({ name: 'portfolio' })),
        apiGet('/api/v1/positions/summary').then(() => ({ name: 'positions' })),
        apiGet('/api/v1/risk/status').then(() => ({ name: 'risk' })),
        apiGet('/api/v1/control/status').then(() => ({ name: 'control' })),
        apiGet('/api/v1/alerts/summary').then(() => ({ name: 'alerts' })),
        apiGet('/api/v1/whale/status').then(() => ({ name: 'whale' })),
        apiGet('/api/v1/news/status').then(() => ({ name: 'news' })),
        apiGet('/api/v1/health/status').then(() => ({ name: 'health' })),
        apiGet('/api/v1/journal/status').then(() => ({ name: 'journal' })),
        apiGet('/api/v1/calendar/status').then(() => ({ name: 'calendar' })),
        apiGet('/api/v1/webhooks/status').then(() => ({ name: 'webhooks' })),
        apiGet('/api/v1/billing/status').then(() => ({ name: 'billing' })),
        apiGet('/api/v1/public/health').then(() => ({ name: 'public' })),
    ]);

    for (const result of results) {
        if (result.status === 'fulfilled') {
            const { name, data } = result.value;
            const card = document.querySelector(`.status-card[data-service="${name}"]`);
            if (card) {
                const badge = card.querySelector('.status-badge');
                badge.textContent = 'Online';
                badge.className = 'status-badge online';
                card.querySelector('.status-card-header i').style.color = 'var(--accent)';
            }
        }
    }
}

// ============================================================
// OVERVIEW DASHBOARD DATA
// ============================================================

async function loadOverviewData() {
    // Load portfolio value & P&L
    try {
        const portfolio = await apiGet('/api/v1/portfolio');
        const equity = portfolio.total_equity || 0;
        const pnl = portfolio.total_pnl || 0;
        const pnlPct = portfolio.total_return_pct || 0;
        const exposure = portfolio.total_exposure || 0;
        const buyingPower = portfolio.buying_power || 0;
        const nPositions = portfolio.n_open_positions || 0;

        setOvValue('ov-portfolio-value', '$' + Number(equity).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2}));
        setOvValue('ov-pnl-amount', (pnl >= 0 ? '+' : '') + '$' + Number(pnl).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2}), pnl >= 0 ? 'up' : 'down');
        setOvValue('ov-pnl-pct', (pnlPct >= 0 ? '+' : '') + pnlPct.toFixed(2) + '%', pnlPct >= 0 ? 'up' : 'down');
        setOvValue('ov-exposure', '$' + Number(exposure).toLocaleString());
        setOvValue('ov-buying-power', '$' + Number(buyingPower).toLocaleString());
        setOvValue('ov-open-positions', nPositions);

        // Daily/Weekly/Monthly P&L
        if (portfolio.daily_pnl != null) {
            setOvValue('ov-daily-pnl', (portfolio.daily_pnl >= 0 ? '+' : '') + '$' + Number(portfolio.daily_pnl).toLocaleString(undefined, {minimumFractionDigits: 2}), portfolio.daily_pnl >= 0 ? 'up' : 'down');
        }
        if (portfolio.weekly_pnl != null) {
            setOvValue('ov-weekly-pnl', (portfolio.weekly_pnl >= 0 ? '+' : '') + '$' + Number(portfolio.weekly_pnl).toLocaleString(undefined, {minimumFractionDigits: 2}), portfolio.weekly_pnl >= 0 ? 'up' : 'down');
        }
        if (portfolio.monthly_pnl != null) {
            setOvValue('ov-monthly-pnl', (portfolio.monthly_pnl >= 0 ? '+' : '') + '$' + Number(portfolio.monthly_pnl).toLocaleString(undefined, {minimumFractionDigits: 2}), portfolio.monthly_pnl >= 0 ? 'up' : 'down');
        }

        const changeEl = document.getElementById('ov-portfolio-change');
        if (changeEl) {
            changeEl.className = 'overview-hero-change ' + (pnl >= 0 ? 'up' : 'down');
        }
    } catch (e) {}

    // Load AI confidence & predictions
    try {
        const [predData, accData] = await Promise.allSettled([
            apiGet('/api/v1/predictions'),
            apiGet('/api/v1/predictions/accuracy')
        ]);

        if (predData.status === 'fulfilled' && predData.value) {
            const pred = predData.value;
            const confidence = pred.ensemble_confidence != null ? (pred.ensemble_confidence * 100) : (pred.confidence != null ? pred.confidence * 100 : null);
            if (confidence != null) {
                setOvValue('ov-ai-confidence', confidence.toFixed(0) + '%');
                const ring = document.getElementById('ov-ai-confidence-ring');
                if (ring) {
                    const circumference = 339.292;
                    const offset = circumference - (confidence / 100) * circumference;
                    ring.style.strokeDashoffset = offset;
                    if (confidence >= 70) ring.style.stroke = 'var(--green)';
                    else if (confidence >= 40) ring.style.stroke = 'var(--yellow)';
                    else ring.style.stroke = 'var(--red)';
                }
            }
            setOvValue('ov-signal-strength', pred.signal_strength != null ? (pred.signal_strength * 100).toFixed(0) + '%' : '--');
            setOvValue('ov-model-consensus', pred.model_consensus != null ? (pred.model_consensus * 100).toFixed(0) + '%' : '--');
            setOvValue('ov-regime', pred.regime || pred.market_regime || '--');
            setOvValue('ov-top-signal', pred.top_signal || pred.signal || '--');
        }

        if (accData.status === 'fulfilled' && accData.value) {
            const acc = accData.value;
            if (!document.getElementById('ov-ai-confidence').textContent || document.getElementById('ov-ai-confidence').textContent === '--') {
                const avgAcc = acc.overall_accuracy || acc.average_accuracy || null;
                if (avgAcc != null) {
                    const pct = (avgAcc * 100).toFixed(0);
                    setOvValue('ov-ai-confidence', pct + '%');
                    const ring = document.getElementById('ov-ai-confidence-ring');
                    if (ring) {
                        const circumference = 339.292;
                        const offset = circumference - (avgAcc) * circumference;
                        ring.style.strokeDashoffset = offset;
                    }
                }
            }
        }
    } catch (e) {}

    // Load market status
    try {
        const markets = await apiGet('/api/v1/markets');
        if (markets) {
            const btc = markets.btc || markets.BTC || {};
            const eth = markets.eth || markets.ETH || {};
            setOvValue('ov-btc-price', btc.price ? '$' + Number(btc.price).toLocaleString() : '--');
            setOvValue('ov-eth-price', eth.price ? '$' + Number(eth.price).toLocaleString() : '--');
            setOvValue('ov-24h-volume', markets.total_volume ? '$' + Number(markets.total_volume).toLocaleString() : '--');
            setOvValue('ov-btc-dominance', markets.btc_dominance != null ? markets.btc_dominance.toFixed(1) + '%' : '--');
            setOvValue('ov-fear-greed', markets.fear_greed_index != null ? markets.fear_greed_index : '--');
            setOvValue('ov-gas-price', markets.gas_price != null ? markets.gas_price + ' Gwei' : '--');
            setOvValue('ov-volatility', markets.volatility_index != null ? markets.volatility_index.toFixed(1) + '%' : '--');
        }
    } catch (e) {}

    // Load AI insights
    try {
        const insights = await apiGet('/api/v1/predictions/insights');
        renderInsights(insights);
    } catch (e) {
        try {
            const pred = await apiGet('/api/v1/predictions');
            if (pred && pred.insights) {
                renderInsights(pred.insights);
            } else {
                renderInsights([]);
            }
        } catch (e2) {
            renderInsights([]);
        }
    }

    // Load self-evaluation dashboard
    try {
        await loadSelfEvaluationDashboard();
    } catch (e) {}
}

function setOvValue(id, value, className) {
    const el = document.getElementById(id);
    if (!el) return;
    el.textContent = value;
    if (className) {
        el.className = 'ov-metric-value ' + className;
    }
}

function renderInsights(insights) {
    const container = document.getElementById('ov-insights-list');
    if (!container) return;

    if (!insights || (Array.isArray(insights) && insights.length === 0)) {
        container.innerHTML = '<div class="insight-empty"><i class="fas fa-lightbulb" style="opacity:0.3;font-size:24px;display:block;margin-bottom:8px;"></i>No AI insights available yet. Data will appear as the system analyzes market conditions.</div>';
        return;
    }

    const items = Array.isArray(insights) ? insights : (insights.insights || []);
    if (items.length === 0) {
        container.innerHTML = '<div class="insight-empty">No recent insights.</div>';
        return;
    }

    container.innerHTML = items.slice(0, 5).map(function(ins) {
        const sentiment = ins.sentiment || ins.direction || 'neutral';
        const icon = sentiment === 'bullish' ? 'fa-arrow-up' : sentiment === 'bearish' ? 'fa-arrow-down' : 'fa-minus';
        const time = ins.timestamp ? new Date(ins.timestamp).toLocaleTimeString() : ins.time || '';
        return '<div class="insight-item ' + sentiment + '">' +
            '<div class="insight-icon"><i class="fas ' + icon + '"></i></div>' +
            '<div class="insight-content">' +
            '<div class="insight-title">' + (ins.title || ins.signal || 'Signal') + '</div>' +
            '<div class="insight-desc">' + (ins.description || ins.reason || '') + '</div>' +
            '</div>' +
            '<div class="insight-time">' + time + '</div>' +
            '</div>';
    }).join('');
}

// ============================================================
// SELF-EVALUATION DASHBOARD
// ============================================================

async function loadSelfEvaluationDashboard() {
    try {
        const data = await apiGet('/api/v1/health/dashboard');
        renderSelfEvaluationDashboard(data);
    } catch (err) {
        console.error('Failed to load self-evaluation dashboard:', err);
        const body = document.getElementById('self-eval-body');
        if (body) body.innerHTML = '<div class="self-eval-error"><i class="fas fa-exclamation-circle"></i> Failed to load self-evaluation data</div>';
    }
}

function renderSelfEvaluationDashboard(data) {
    if (!data) return;

    // Overall health score badge
    const badge = document.getElementById('se-health-score');
    if (badge) {
        const score = data.overall_health != null ? data.overall_health : (data.health_score || 0);
        const pct = (score * 100).toFixed(0);
        badge.textContent = pct + '%';
        badge.className = 'self-eval-badge ' + (
            score >= 0.8 ? 'health-good' :
            score >= 0.5 ? 'health-warn' :
            'health-bad'
        );
    }

    // Render component cards
    const body = document.getElementById('self-eval-body');
    if (!body) return;

    const components = data.components || data.component_status || {};
    const componentKeys = Object.keys(components);
    if (componentKeys.length === 0) {
        body.innerHTML = '<div class="self-eval-empty"><i class="fas fa-chart-line"></i> No component data available yet.</div>';
        return;
    }

    let html = '<div class="self-eval-grid">';
    for (const [key, comp] of Object.entries(components)) {
        if (!comp) continue;
        const label = key.replace(/_/g, ' ').replace(/\b\w/g, function(c) { return c.toUpperCase(); });
        const status = comp.status || 'unknown';
        const statusClass = status === 'healthy' ? 'comp-healthy' : status === 'degraded' ? 'comp-degraded' : 'comp-down';
        const statusIcon = status === 'healthy' ? 'fa-check-circle' : status === 'degraded' ? 'fa-exclamation-triangle' : 'fa-times-circle';
        const score = comp.score != null ? (comp.score * 100).toFixed(0) + '%' : '--';

        html += '<div class="self-eval-card ' + statusClass + '">';
        html += '<div class="self-eval-card-header"><i class="fas ' + statusIcon + '"></i> ' + label + '</div>';
        html += '<div class="self-eval-card-body">';
        html += '<div class="self-eval-card-score">' + score + '</div>';
        html += '<div class="self-eval-card-status">' + status.charAt(0).toUpperCase() + status.slice(1) + '</div>';

        // Add extra details if available
        const details = comp.details || {};
        const detailKeys = Object.keys(details).filter(function(k) { return k !== 'status' && k !== 'score'; });
        if (detailKeys.length > 0) {
            html += '<div class="self-eval-card-details">';
            for (const dk of detailKeys.slice(0, 3)) {
                const dv = details[dk];
                const displayVal = typeof dv === 'number' && dv < 1 ? (dv * 100).toFixed(1) + '%' : dv;
                html += '<span class="self-eval-detail-item"><span class="sed-label">' + dk.replace(/_/g, ' ') + ':</span> <span class="sed-value">' + displayVal + '</span></span>';
            }
            html += '</div>';
        }
        html += '</div></div>';
    }
    html += '</div>';
    body.innerHTML = html;

    // Render alerts
    const alerts = data.alerts || [];
    const alertsContainer = document.getElementById('self-eval-alerts');
    const alertsList = document.getElementById('self-eval-alerts-list');
    if (alertsContainer && alertsList) {
        if (alerts.length > 0) {
            alertsContainer.style.display = 'block';
            alertsList.innerHTML = alerts.map(function(a) {
                const sev = a.severity || a.level || 'info';
                const sevClass = sev === 'critical' ? 'alert-critical' : sev === 'warning' ? 'alert-warning' : 'alert-info';
                const sevIcon = sev === 'critical' ? 'fa-bolt' : sev === 'warning' ? 'fa-exclamation' : 'fa-info-circle';
                return '<div class="self-eval-alert-item ' + sevClass + '">' +
                    '<i class="fas ' + sevIcon + '"></i> ' +
                    '<span class="self-eval-alert-msg">' + (a.message || a.msg || '') + '</span>' +
                    '</div>';
            }).join('');
        } else {
            alertsContainer.style.display = 'none';
        }
    }
}

// ============================================================
// AI COPILOT
// ============================================================

async function sendChatMessage() {
    const input = document.getElementById('copilot-input-field');
    const query = input.value.trim();
    if (!query) return;

    input.value = '';
    addChatMessage('user', query);
    addChatMessage('bot', 'Thinking...', 'thinking');

    try {
        const data = await apiPost('/api/v1/copilot/ask', { query });
        document.querySelector('.chat-message.thinking')?.remove();
        addChatMessage('bot', data.natural_language || data.response || data.answer || 'I processed your request.');
    } catch (err) {
        document.querySelector('.chat-message.thinking')?.remove();
        addChatMessage('bot', 'Sorry, I encountered an error processing your request.');
    }
}

async function askCopilot(query) {
    document.getElementById('copilot-input-field').value = query;
    sendChatMessage();
}

function addChatMessage(role, content, extraClass = '') {
    const chat = document.getElementById('copilot-messages');
    const div = document.createElement('div');
    div.className = `chat-message ${role} ${extraClass}`;
    div.innerHTML = `
        <div class="chat-avatar"><i class="fas fa-${role === 'bot' ? 'robot' : 'user'}"></i></div>
        <div class="chat-bubble"><p>${content}</p></div>
    `;
    chat.appendChild(div);
    chat.scrollTop = chat.scrollHeight;
}

// ============================================================
// WHALE TRACKING
// ============================================================

async function loadWhaleData() {
    try {
        const summary = await apiGet('/api/v1/whale/summary');
        document.getElementById('whale-total').textContent = summary.total_whale_txns_24h ?? '0';
        document.getElementById('whale-exchanges').textContent = summary.total_volume_usd_24h != null ? '$' + Number(summary.total_volume_usd_24h).toLocaleString() : '0';
        document.getElementById('whale-chains').textContent = summary.net_exchange_flow != null ? '$' + Number(summary.net_exchange_flow).toLocaleString() : '0';
        const stablecoinVal = summary.stablecoin_minting && typeof summary.stablecoin_minting === 'object'
            ? Object.values(summary.stablecoin_minting).reduce((s, v) => s + v, 0)
            : 0;
        document.getElementById('whale-stablecoin').textContent = stablecoinVal > 0 ? '$' + Number(stablecoinVal).toLocaleString() : 'N/A';
    } catch (e) {}

    try {
        const alerts = await apiGet('/api/v1/whale/alerts');
        const tbody = document.getElementById('whale-tbody');
        if (alerts && alerts.length > 0) {
            tbody.innerHTML = alerts.map(a => {
                const fromAddr = a.from_address ? a.from_address.substring(0, 10) + '...' : '-';
                const toAddr = a.to_address ? a.to_address.substring(0, 10) + '...' : '-';
                const time = a.timestamp ? new Date(a.timestamp).toLocaleString() : '-';
                return `
                <tr>
                    <td><strong>${a.token || '-'}</strong></td>
                    <td><span class="badge badge-${a.alert_type === 'whale_buy' ? 'buy' : a.alert_type === 'whale_sell' ? 'sell' : 'neutral'}">${(a.alert_type || '-').replace('whale_', '')}</span></td>
                    <td>${a.amount_usd ? '$' + Number(a.amount_usd).toLocaleString() : '-'}</td>
                    <td>${a.chain || '-'}</td>
                    <td title="${a.from_address || ''}">${fromAddr}</td>
                    <td title="${a.to_address || ''}">${toAddr}</td>
                    <td>${time}</td>
                </tr>`;
            }).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="7" class="empty-state">No whale alerts yet. Connect your data sources to start tracking.</td></tr>';
        }
    } catch (e) {}
}

// ============================================================
// NEWS INTELLIGENCE
// ============================================================

async function loadNewsData() {
    // Load aggregate sentiment
    try {
        const sentiment = await apiGet('/api/v1/news/sentiment');
        // Map backend response to HTML DOM IDs: news-count, news-sentiment, news-bullish, news-bearish
        document.getElementById('news-count').textContent = sentiment.total_news != null ? sentiment.total_news : 'N/A';
        document.getElementById('news-sentiment').textContent = sentiment.avg_sentiment != null ? sentiment.avg_sentiment.toFixed(3) : 'N/A';
        // Calculate bullish/bearish percentages from counts
        const total = (sentiment.positive_count || 0) + (sentiment.negative_count || 0) + (sentiment.neutral_count || 0);
        if (total > 0) {
            document.getElementById('news-bullish').textContent = (sentiment.positive_count / total * 100).toFixed(1) + '%';
            document.getElementById('news-bearish').textContent = (sentiment.negative_count / total * 100).toFixed(1) + '%';
        } else {
            document.getElementById('news-bullish').textContent = 'N/A';
            document.getElementById('news-bearish').textContent = 'N/A';
        }
    } catch (e) {}

    // Load headlines and render as news feed cards (HTML ID: news-feed)
    try {
        const headlines = await apiGet('/api/v1/news/headlines');
        const feed = document.getElementById('news-feed');
        if (feed && headlines && headlines.length > 0) {
            feed.innerHTML = headlines.map(h => {
                const symbols = h.symbols && h.symbols.length > 0 ? h.symbols.join(', ') : '';
                const sentLabel = h.sentiment != null ? (h.sentiment > 0.1 ? '🟢 Positive' : h.sentiment < -0.1 ? '🔴 Negative' : '⚪ Neutral') : '';
                const sentVal = h.sentiment != null ? h.sentiment.toFixed(3) : '';
                const relevance = h.relevance_score != null ? (h.relevance_score * 100).toFixed(0) + '%' : '';
                const time = h.published_at ? new Date(h.published_at).toLocaleString() : '';
                const cats = h.categories && h.categories.length > 0 ? h.categories.join(', ') : '';
                return `
                <div class="news-card">
                    <div class="news-card-header">
                        <span class="news-title">${h.title || '-'}</span>
                        <span class="news-source">${h.source || ''}</span>
                    </div>
                    <div class="news-card-meta">
                        ${symbols ? '<span class="news-tags">' + symbols.split(', ').map(s => '<span class="tag">' + s + '</span>').join('') + '</span>' : ''}
                        ${sentLabel ? '<span class="news-sentiment-badge">' + sentLabel + ' (' + sentVal + ')</span>' : ''}
                        ${relevance ? '<span class="news-relevance">Relevance: ' + relevance + '</span>' : ''}
                        ${cats ? '<span class="news-categories">' + cats + '</span>' : ''}
                        ${time ? '<span class="news-time">' + time + '</span>' : ''}
                    </div>
                </div>`;
            }).join('');
        } else if (feed) {
            feed.innerHTML = '<div class="news-placeholder">No news articles available</div>';
        }
    } catch (e) {}
}

// ============================================================
// PORTFOLIO HEALTH
// ============================================================

async function checkPortfolioHealth() {
    try {
        const data = await apiGet('/api/v1/health/status');
        const score = data.composite_score ?? data.score ?? 0;
        document.getElementById('gauge-score').textContent = Math.round(score);
        var gaugeAngle = (score / 100) * 180;
        document.getElementById('gauge-fill').style.background =
            `conic-gradient(var(--accent) 0deg, var(--yellow) ${gaugeAngle}deg, var(--red) 360deg)`;
        document.getElementById('health-rating').textContent = data.rating || 'N/A';

        var dims = data.dimensions || [];
        var dimMap = {
            'profitability': ['dim-profitability', 'bar-profitability'],
            'risk_control': ['dim-risk', 'bar-risk'],
            'diversification': ['dim-diversification', 'bar-diversification'],
            'drawdown_control': ['dim-drawdown', 'bar-drawdown'],
            'consistency': ['dim-consistency', 'bar-consistency']
        };

        for (var i = 0; i < dims.length; i++) {
            var dim = dims[i];
            var ids = dimMap[dim.name];
            if (ids) {
                document.getElementById(ids[0]).textContent = Math.round(dim.score);
                document.getElementById(ids[1]).style.width = dim.score + '%';
            }
        }

        var concerns = data.top_concerns || data.recommendations || [];
        var el = document.getElementById('health-concerns');
        if (concerns.length > 0) {
            el.innerHTML = '<h3>Concerns & Recommendations</h3>' +
                concerns.map(function(c) { return '<p style="margin-bottom:6px;font-size:13px;color:var(--text-secondary)">• ' + c + '</p>'; }).join('');
        }
    } catch (e) {}
}

// ============================================================
// TRADE JOURNAL
// ============================================================

async function loadJournalData() {
    console.log('>>> loadJournalData() START');
    try {
        console.log('>>> Fetching journal/summary...');
        const summary = await apiGet('/api/v1/journal/summary');
        console.log('>>> Journal summary received:', summary);
        
        // Check all DOM elements exist
        const ids = ['journal-winrate', 'journal-pnl', 'journal-trades', 'journal-holdtime',
                     'journal-avgwin', 'journal-avgloss', 'journal-profitfactor', 'journal-open'];
        ids.forEach(id => {
            const el = document.getElementById(id);
            if (!el) console.error('CRITICAL: DOM element #' + id + ' NOT FOUND!');
        });
        
        document.getElementById('journal-winrate').textContent = summary.win_rate != null ? (summary.win_rate * 100).toFixed(1) + '%' : '—';
        document.getElementById('journal-pnl').textContent = summary.total_pnl != null ? '$' + Number(summary.total_pnl).toLocaleString() : '—';
        document.getElementById('journal-trades').textContent = summary.total_trades ?? '—';
        document.getElementById('journal-holdtime').textContent = summary.avg_holding_period != null ? summary.avg_holding_period.toFixed(1) + 'h' : '—';
        document.getElementById('journal-avgwin').textContent = summary.avg_win != null ? '$' + Number(summary.avg_win).toFixed(2) : '—';
        document.getElementById('journal-avgloss').textContent = summary.avg_loss != null ? '$' + Number(summary.avg_loss).toFixed(2) : '—';
        document.getElementById('journal-profitfactor').textContent = summary.profit_factor != null ? summary.profit_factor.toFixed(2) : '—';
        document.getElementById('journal-open').textContent = summary.open_trades ?? '—';
    } catch (e) {
        console.error('Journal summary error:', e);
    }

    try {
        const open = await apiGet('/api/v1/journal/open');
        const tbody = document.getElementById('journal-open-tbody');
        if (open && open.length > 0) {
            tbody.innerHTML = open.map(t => {
                var sideColor = t.side === 'long' ? 'var(--accent)' : 'var(--red)';
                return '<tr>' +
                    '<td>' + (t.symbol || '-') + '</td>' +
                    '<td style="color:' + sideColor + '">' + (t.side || '-') + '</td>' +
                    '<td>' + (t.entry_price ? '$' + Number(t.entry_price).toFixed(2) : '-') + '</td>' +
                    '<td>' + (t.quantity ?? '-') + '</td>' +
                    '<td>' + (t.entry_time ? new Date(t.entry_time).toLocaleString() : '-') + '</td>' +
                    '<td>' + (t.strategy || '-') + '</td>' +
                    '<td>' + (t.regime_at_entry || '-') + '</td>' +
                    '<td style="max-width:150px;overflow:hidden;text-overflow:ellipsis" title="' + (t.entry_reason || '') + '">' + (t.entry_reason || '-') + '</td>' +
                    '<td>' + ((t.tags || []).join(', ') || '-') + '</td>' +
                '</tr>';
            }).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="9" class="empty-state">No open trades.</td></tr>';
        }
    } catch (e) {}

    try {
        const closed = await apiGet('/api/v1/journal/closed');
        const tbody = document.getElementById('journal-closed-tbody');
        if (closed && closed.length > 0) {
            tbody.innerHTML = closed.map(t => {
                var sideColor = t.side === 'long' ? 'var(--accent)' : 'var(--red)';
                var pnlColor = (t.pnl || 0) >= 0 ? 'var(--accent)' : 'var(--red)';
                var ratingColor;
                switch (t.rating) {
                    case 'excellent': ratingColor = '#2ed573'; break;
                    case 'good': ratingColor = '#7bed9f'; break;
                    case 'fair': ratingColor = '#ffa502'; break;
                    case 'poor': ratingColor = '#ff4757'; break;
                    default: ratingColor = '#747d8c';
                }
                return '<tr>' +
                    '<td>' + (t.symbol || '-') + '</td>' +
                    '<td style="color:' + sideColor + '">' + (t.side || '-') + '</td>' +
                    '<td>' + (t.entry_price ? '$' + Number(t.entry_price).toFixed(2) : '-') + '</td>' +
                    '<td>' + (t.exit_price ? '$' + Number(t.exit_price).toFixed(2) : '-') + '</td>' +
                    '<td style="color:' + pnlColor + ';font-weight:600">' + (t.pnl != null ? '$' + Number(t.pnl).toFixed(2) : '-') + '</td>' +
                    '<td style="color:' + pnlColor + '">' + (t.pnl_pct != null ? Number(t.pnl_pct).toFixed(1) + '%' : '-') + '</td>' +
                    '<td><span style="padding:2px 8px;border-radius:100px;font-size:11px;font-weight:600;background:' + ratingColor + '22;color:' + ratingColor + '">' + (t.rating || '-') + '</span></td>' +
                    '<td style="max-width:150px;overflow:hidden;text-overflow:ellipsis" title="' + ((t.mistakes || []).join('; ')) + '">' + ((t.mistakes || []).join('; ') || '-') + '</td>' +
                    '<td style="max-width:150px;overflow:hidden;text-overflow:ellipsis" title="' + ((t.lessons || []).join('; ')) + '">' + ((t.lessons || []).join('; ') || '-') + '</td>' +
                    '<td>' + (t.strategy || '-') + '</td>' +
                '</tr>';
            }).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="10" class="empty-state">No closed trades yet.</td></tr>';
        }
    } catch (e) {}
}

// Screenshot attachment for Trade Journal
var selectedScreenshotFile = null;

function showScreenshotUpload(tradeId, tradeInfo) {
    document.getElementById('screenshot-trade-id').value = tradeId || '';
    document.getElementById('screenshot-trade-info').textContent = tradeInfo || 'Attach screenshot to trade';
    document.getElementById('screenshot-modal').classList.remove('hidden');
}

function closeScreenshotModal() {
    document.getElementById('screenshot-modal').classList.add('hidden');
    clearScreenshotPreview();
    selectedScreenshotFile = null;
}

function previewScreenshot(event) {
    var file = event.target.files[0];
    if (!file) return;
    if (file.size > 5 * 1024 * 1024) {
        showNotification('File too large. Maximum 5MB allowed.', 'error');
        return;
    }
    selectedScreenshotFile = file;
    var reader = new FileReader();
    reader.onload = function(e) {
        var preview = document.getElementById('screenshot-preview');
        var img = document.getElementById('screenshot-preview-img');
        img.src = e.target.result;
        preview.style.display = 'block';
    };
    reader.readAsDataURL(file);
}

function clearScreenshotPreview() {
    document.getElementById('screenshot-preview').style.display = 'none';
    document.getElementById('screenshot-preview-img').src = '';
    document.getElementById('screenshot-file-input').value = '';
    selectedScreenshotFile = null;
}

async function uploadScreenshot(event) {
    event.preventDefault();
    var tradeId = document.getElementById('screenshot-trade-id').value;
    if (!tradeId) {
        showNotification('No trade selected.', 'error');
        return;
    }
    if (!selectedScreenshotFile) {
        showNotification('Please select a screenshot file.', 'error');
        return;
    }
    var btn = document.getElementById('screenshot-upload-btn');
    btn.disabled = true;
    btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Uploading...';
    try {
        var formData = new FormData();
        formData.append('file', selectedScreenshotFile);
        formData.append('trade_id', tradeId);
        var notes = document.getElementById('screenshot-notes').value;
        if (notes) formData.append('notes', notes);
        var response = await fetch('/api/v1/journal/screenshot', {
            method: 'POST',
            headers: { 'Authorization': 'Bearer ' + (localStorage.getItem('token') || '') },
            body: formData
        });
        if (!response.ok) throw new Error('Upload failed');
        showNotification('Screenshot uploaded successfully!', 'success');
        closeScreenshotModal();
        loadJournalData();
    } catch(e) {
        showNotification('Error uploading screenshot: ' + (e.message || 'Unknown error'), 'error');
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-upload"></i> Upload';
    }
}

// ============================================================
// ECONOMIC CALENDAR
// ============================================================

async function loadCalendarData() {
    try {
        const dashboard = await apiGet('/api/v1/calendar/dashboard');
        document.getElementById('cal-upcoming').textContent = dashboard.total_upcoming_events != null ? dashboard.total_upcoming_events : '—';
        document.getElementById('cal-critical').textContent = dashboard.critical_events != null ? dashboard.critical_events : '—';
        document.getElementById('cal-high-risk').textContent = dashboard.high_risk_events != null ? dashboard.high_risk_events : '—';
        document.getElementById('cal-moderate-risk').textContent = dashboard.moderate_risk_events != null ? dashboard.moderate_risk_events : '—';
        document.getElementById('cal-exposure').textContent = dashboard.total_exposure_at_risk != null ? '$' + Number(dashboard.total_exposure_at_risk).toLocaleString() : '—';
    } catch (e) {}

    try {
        const events = await apiGet('/api/v1/calendar/upcoming');
        const tbody = document.getElementById('calendar-tbody');
        if (events && events.length > 0) {
            tbody.innerHTML = events.map(e => {
                const imp = e.importance || 'low';
                const impColor = imp === 'critical' ? '#7c3aed' : imp === 'high' ? '#ef4444' : imp === 'medium' ? '#ff9800' : '#6b7280';
                const impBg = imp === 'critical' ? 'rgba(124,58,237,0.15)' : imp === 'high' ? 'rgba(239,68,68,0.15)' : imp === 'medium' ? 'rgba(255,152,0,0.15)' : 'rgba(100,116,139,0.15)';
                const cat = e.category || '-';
                const catLabel = cat.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
                const eventTime = e.event_time ? new Date(e.event_time).toLocaleString() : '-';
                const prev = e.previous_value != null ? e.previous_value : '-';
                const expected = e.expected_value != null ? e.expected_value : '-';
                const actual = e.actual_value != null ? e.actual_value : '-';
                const symbols = e.symbols_affected && e.symbols_affected.length > 0 ? e.symbols_affected.join(', ') : '-';
                return `
                <tr>
                    <td title="${e.description || ''}">${e.title || '-'}</td>
                    <td>${eventTime}</td>
                    <td>${catLabel}</td>
                    <td><span style="padding:2px 8px;border-radius:100px;font-size:11px;font-weight:600;background:${impBg};color:${impColor}">${imp}</span></td>
                    <td>${prev}</td>
                    <td>${expected}</td>
                    <td>${actual}</td>
                    <td>${symbols}</td>
                </tr>`;
            }).join('');
        }
    } catch (e) {}
}

// ============================================================
// PORTFOLIO
// ============================================================

async function loadPortfolioData() {
    try {
        const data = await apiGet('/api/v1/portfolio');
        // Hero section - portfolio summary stats
        const setPfVal = (id, val, prefix, decimals) => {
            const el = document.getElementById(id);
            if (!el) return;
            if (val != null && val !== undefined) {
                el.textContent = (prefix || '') + Number(val).toLocaleString(undefined, {minimumFractionDigits: decimals || 2, maximumFractionDigits: decimals || 2});
            } else {
                el.textContent = '—';
            }
        };
        setPfVal('pf-equity', data.total_equity, '$');
        setPfVal('pf-buying-power', data.buying_power, '$');
        setPfVal('pf-exposure', data.total_exposure, '$');
        setPfVal('pf-allocation', data.exposure_ratio != null ? (data.exposure_ratio * 100).toFixed(1) + '%' : '—');

        // P&L display
        const pnlEl = document.getElementById('pf-total-pnl');
        if (pnlEl) {
            const pnl = data.total_pnl || 0;
            pnlEl.textContent = (pnl >= 0 ? '+' : '') + '$' + Number(pnl).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
            pnlEl.style.color = pnl >= 0 ? 'var(--accent)' : 'var(--red)';
        }
        const dayEl = document.getElementById('pf-day-change');
        if (dayEl) {
            const day = data.day_change_pct || 0;
            dayEl.textContent = (day >= 0 ? '+' : '') + day.toFixed(2) + '%';
            dayEl.style.color = day >= 0 ? 'var(--accent)' : 'var(--red)';
        }

        // --- Diversification Score ---
        const divScore = data.diversification_score != null ? data.diversification_score : 0.5;
        const scoreEl = document.getElementById('pf-diversification-score');
        if (scoreEl) {
            const pct = Math.round(divScore * 100);
            scoreEl.textContent = pct;
            const arc = document.getElementById('pf-diversification-arc');
            if (arc) {
                const circumference = 2 * Math.PI * 52; // r=52
                const offset = circumference * (1 - divScore);
                arc.style.strokeDasharray = circumference;
                arc.style.strokeDashoffset = offset;
                arc.style.stroke = pct >= 70 ? 'var(--green)' : pct >= 40 ? 'var(--yellow)' : 'var(--red)';
            }
        }
        const nAssetsEl = document.getElementById('pf-n-assets');
        if (nAssetsEl) nAssetsEl.textContent = data.n_assets || 0;
        const nStratsEl = document.getElementById('pf-n-strategies');
        if (nStratsEl) nStratsEl.textContent = data.n_strategies || 0;
        const concEl = document.getElementById('pf-concentration');
        if (concEl) concEl.textContent = data.top_asset_concentration != null ? (data.top_asset_concentration * 100).toFixed(0) + '%' : '—';

        // --- Rebalancing Suggestions ---
        const rebalBody = document.getElementById('pf-rebalancing-body');
        if (rebalBody) {
            const suggestions = data.rebalancing_suggestions || [];
            if (suggestions.length > 0) {
                rebalBody.innerHTML = suggestions.map(s => {
                    const action = (s.action || 'buy').toLowerCase();
                    const iconClass = action === 'buy' ? 'buy' : action === 'sell' ? 'sell' : 'warn';
                    return `<div class="pf-rebalancing-item rebalance-${iconClass}">
                        <div class="pf-rebalancing-icon ${iconClass}"><i class="fas fa-${action === 'buy' ? 'arrow-up' : action === 'sell' ? 'arrow-down' : 'exclamation'}"></i></div>
                        <div class="pf-rebalancing-info">
                            <div class="pf-rebalancing-asset">${s.asset || s.symbol || 'Unknown'}</div>
                            <div class="pf-rebalancing-desc">${s.reason || s.description || ''}</div>
                        </div>
                        <span class="pf-rebalancing-action ${iconClass}">${action.toUpperCase()}</span>
                    </div>`;
                }).join('');
            } else {
                rebalBody.innerHTML = '<div class="pf-rebalancing-empty">No rebalancing needed</div>';
            }
        }
    } catch (e) {}

    // --- Holdings Table ---
    try {
        const holdings = await apiGet('/api/v1/portfolio/holdings');
        const tbody = document.getElementById('portfolio-tbody');
        if (tbody && holdings && holdings.length > 0) {
            tbody.innerHTML = holdings.map(h => {
                const pnl = h.pnl || 0;
                const pnlPct = h.pnl_pct || 0;
                return `<tr>
                    <td><strong>${h.asset || h.symbol || '-'}</strong></td>
                    <td>${h.amount != null ? Number(h.amount).toLocaleString() : '-'}</td>
                    <td>${h.value_usd ? '$' + Number(h.value_usd).toLocaleString() : '-'}</td>
                    <td>${h.portfolio_pct != null ? (h.portfolio_pct * 100).toFixed(1) + '%' : '-'}</td>
                    <td style="color:${pnl >= 0 ? 'var(--accent)' : 'var(--red)'}">${pnl >= 0 ? '+' : ''}$${Number(pnl).toLocaleString()}</td>
                    <td style="color:${pnlPct >= 0 ? 'var(--accent)' : 'var(--red)'}">${pnlPct >= 0 ? '+' : ''}${pnlPct.toFixed(2)}%</td>
                </tr>`;
            }).join('');
        } else if (tbody) {
            tbody.innerHTML = '<tr><td colspan="6" class="table-empty">No holdings data available.</td></tr>';
        }
    } catch (e) {
        const tbody = document.getElementById('portfolio-tbody');
        if (tbody) tbody.innerHTML = '<tr><td colspan="6" class="table-empty">Failed to load holdings.</td></tr>';
    }

    // --- Asset Breakdown ---
    try {
        const alloc = await apiGet('/api/v1/portfolio/allocation');
        const breakContainer = document.getElementById('pf-breakdown-container');
        if (breakContainer && alloc && alloc.allocations) {
            const items = Object.values(alloc.allocations);
            if (items.length > 0) {
                const colors = ['var(--accent)', '#818cf8', '#f59e0b', '#ef4444', '#ec4899', '#14b8a6', '#8b5cf6', '#f97316', '#06b6d4', '#84cc16'];
                const totalWeight = items.reduce((s, a) => s + (a.weight || 0), 0);
                breakContainer.innerHTML = items.map((a, i) => {
                    const pct = totalWeight > 0 ? ((a.weight || 0) / totalWeight * 100) : 0;
                    const color = colors[i % colors.length];
                    return `<div class="pf-breakdown-item">
                        <div class="pf-breakdown-color" style="background:${color};"></div>
                        <span class="pf-breakdown-name">${a.symbol || a.strategy || '-'}</span>
                        <div class="pf-breakdown-bar-container">
                            <div class="pf-breakdown-bar" style="width:${pct}%;background:${color};"></div>
                        </div>
                        <span class="pf-breakdown-pct">${pct.toFixed(1)}%</span>
                        <span class="pf-breakdown-value">${a.size_usd ? '$' + Number(a.size_usd).toLocaleString() : ''}</span>
                    </div>`;
                }).join('');
            } else {
                breakContainer.innerHTML = '<div class="pf-breakdown-empty">No allocation data available.</div>';
            }
        } else if (breakContainer) {
            breakContainer.innerHTML = '<div class="pf-breakdown-empty">No allocation data available.</div>';
        }
    } catch (e) {}

    // --- Performance Metrics ---
    try {
        const summary = await apiGet('/api/v1/positions/summary');
        if (summary) {
            const closed = summary.recent_closed || [];
            const wins = closed.filter(p => (p.total_pnl || 0) > 0);
            const losses = closed.filter(p => (p.total_pnl || 0) < 0);
            const winRate = closed.length > 0 ? (wins.length / closed.length * 100) : 0;
            const avgWin = wins.length > 0 ? wins.reduce((s, p) => s + (p.total_pnl || 0), 0) / wins.length : 0;
            const avgLoss = losses.length > 0 ? Math.abs(losses.reduce((s, p) => s + (p.total_pnl || 0), 0) / losses.length) : 0;
            const profitFactor = avgLoss > 0 ? (winRate / 100 * avgWin) / ((1 - winRate / 100) * avgLoss) : closed.length > 0 ? 999 : 0;

            document.getElementById('perf-win-rate').textContent = winRate.toFixed(1) + '%';
            document.getElementById('perf-profit-factor').textContent = profitFactor.toFixed(2);
            document.getElementById('perf-avg-win').textContent = avgWin > 0 ? '$' + avgWin.toFixed(2) : '—';
            document.getElementById('perf-avg-loss').textContent = avgLoss > 0 ? '$' + avgLoss.toFixed(2) : '—';
        }
    } catch (e) {}

    // Placeholder values for metrics not yet available from API
    document.getElementById('perf-sharpe').textContent = '—';
    document.getElementById('perf-max-dd').textContent = '—';

    // Load portfolio history chart
    loadPortfolioHistory();
}

// Portfolio History Chart
var pfHistoryChart = null;
var pfHistorySeries = null;

async function loadPortfolioHistory() {
    var container = document.getElementById('pf-history-chart');
    if (!container) return;
    var range = document.getElementById('pf-history-range');
    var period = range ? range.value : '1m';
    try {
        container.innerHTML = '<div class="pf-history-loading">Loading portfolio history...</div>';
        var data = await apiGet('/api/v1/portfolio/history?period=' + period);
        if (!data || !data.points || data.points.length === 0) {
            container.innerHTML = '<div class="pf-history-loading">No history data available</div>';
            return;
        }
        // Destroy previous chart if exists
        if (pfHistoryChart) {
            pfHistoryChart.remove();
            pfHistoryChart = null;
            pfHistorySeries = null;
        }
        container.innerHTML = '';
        pfHistoryChart = LightweightCharts.createChart(container, {
            layout: { background: { type: 'solid', color: 'transparent' }, textColor: '#d1d5db' },
            grid: { vertLines: { color: 'rgba(255,255,255,0.05)' }, horzLines: { color: 'rgba(255,255,255,0.05)' } },
            rightPriceScale: { borderColor: 'rgba(255,255,255,0.1)' },
            timeScale: { borderColor: 'rgba(255,255,255,0.1)', timeVisible: true },
            width: container.clientWidth,
            height: 300
        });
        pfHistorySeries = pfHistoryChart.addAreaSeries({
            lineColor: '#22c55e',
            topColor: 'rgba(34,197,94,0.3)',
            bottomColor: 'rgba(34,197,94,0.01)',
            lineWidth: 2
        });
        var chartData = data.points.map(function(p) {
            return { time: Math.floor(new Date(p.timestamp || p.date).getTime() / 1000), value: p.equity || p.value };
        });
        pfHistorySeries.setData(chartData);
        pfHistoryChart.timeScale().fitContent();
    } catch(e) {
        container.innerHTML = '<div class="pf-history-loading">Error loading history</div>';
        console.error('Portfolio history error:', e);
    }
}

// ============================================================
// POSITIONS
// ============================================================

async function loadPositionsData() {
    console.log('>>> loadPositionsData() START');
    try {
        console.log('>>> Fetching positions/summary...');
        const summary = await apiGet('/api/v1/positions/summary');
        console.log('>>> Positions summary received:', summary);
        
        const el1 = document.getElementById('pos-open-count');
        const el2 = document.getElementById('pos-total-pnl');
        const el3 = document.getElementById('pos-unrealized-pnl');
        const el4 = document.getElementById('pos-total-exposure');
        console.log('>>> Position DOM elements found:', !!el1, !!el2, !!el3, !!el4);
        
        document.getElementById('pos-open-count').textContent = summary.n_open ?? '—';
        document.getElementById('pos-total-pnl').textContent = summary.total_pnl ? '$' + Number(summary.total_pnl).toLocaleString() : '—';
        document.getElementById('pos-unrealized-pnl').textContent = summary.total_unrealized_pnl ? '$' + Number(summary.total_unrealized_pnl).toLocaleString() : '—';
        document.getElementById('pos-total-exposure').textContent = summary.total_exposure ? '$' + Number(summary.total_exposure).toLocaleString() : '—';

        if (summary.open_positions && summary.open_positions.length > 0) {
            const tbody = document.getElementById('positions-tbody');
            tbody.innerHTML = summary.open_positions.map(p => `
                <tr>
                    <td>${p.symbol || '-'}</td>
                    <td style="color:${p.direction > 0 ? 'var(--accent)' : 'var(--red)'}">${p.direction > 0 ? 'LONG' : 'SHORT'}</td>
                    <td>${p.quantity || '-'}</td>
                    <td>${p.entry_price ? '$' + p.entry_price : '-'}</td>
                    <td>${p.current_price ? '$' + p.current_price : '-'}</td>
                    <td style="color:${(p.unrealized_pnl || 0) >= 0 ? 'var(--accent)' : 'var(--red)'}">${p.unrealized_pnl ? '$' + Number(p.unrealized_pnl).toFixed(2) : '-'}</td>
                    <td style="color:${(p.return_pct || 0) >= 0 ? 'var(--accent)' : 'var(--red)'}">${p.return_pct != null ? p.return_pct.toFixed(2) + '%' : '-'}</td>
                    <td>${p.leverage != null ? p.leverage + 'x' : '—'}</td>
                    <td>${p.holding_time_hours ? Math.round(p.holding_time_hours) + 'h' : '-'}</td>
                </tr>
            `).join('');
        }
    } catch (e) {}
}

// ============================================================
// RISK MANAGEMENT
// ============================================================

async function loadRiskData() {
    try {
        const status = await apiGet('/api/v1/risk/status');
        const statusEl = document.getElementById('risk-status');
        if (statusEl) {
            statusEl.textContent = status.trading_halted ? 'HALTED' : 'Active';
            statusEl.style.color = status.trading_halted ? 'var(--red)' : 'var(--accent)';
        }
        const breachesEl = document.getElementById('risk-breaches');
        if (breachesEl) breachesEl.textContent = status.n_breaches ?? '—';

        if (status.recent_breaches && status.recent_breaches.length > 0) {
            const tbody = document.getElementById('risk-breaches-tbody');
            if (tbody) {
                tbody.innerHTML = status.recent_breaches.map(b => `
                    <tr>
                        <td>${b.time ? new Date(b.time * 1000).toLocaleString() : '-'}</td>
                        <td style="color:var(--red)">${b.reason || '-'}</td>
                        <td>${b.type || '-'}</td>
                    </tr>
                `).join('');
            }
        }
    } catch (e) {}

    try {
        const limits = await apiGet('/api/v1/risk/limits');
        const criticalEl = document.getElementById('risk-critical');
        if (criticalEl) criticalEl.textContent = limits.trading_halted ? 'Yes' : 'No';

        if (limits.limits && limits.limits.length > 0) {
            const tbody = document.getElementById('risk-limits-tbody');
            if (tbody) {
                tbody.innerHTML = limits.limits.map(l => {
                    const isExceeded = l.current_value > l.limit_value;
                    return `
                        <tr>
                            <td>${l.name || '-'}</td>
                            <td style="color:${isExceeded ? 'var(--red)' : 'var(--accent)'}">${l.current_value ?? '-'}</td>
                            <td>${l.limit_value ?? '-'}</td>
                            <td>${l.unit || '-'}</td>
                            <td><span style="padding:2px 8px;border-radius:100px;font-size:11px;font-weight:600;background:${isExceeded ? 'rgba(239,68,68,0.15)' : 'rgba(0,200,83,0.15)'};color:${isExceeded ? 'var(--red)' : 'var(--accent)'}">${isExceeded ? 'BREACHED' : 'OK'}</span></td>
                        </tr>
                    `;
                }).join('');
            }
        }
    } catch (e) {}

    try {
        const check = await apiGet('/api/v1/risk/check');
        const highEl = document.getElementById('risk-high');
        if (highEl) highEl.textContent = check.n_high ?? '—';

        // Populate Risk Metrics table (risk-tbody)
        const riskTbody = document.getElementById('risk-tbody');
        if (riskTbody && check.checks) {
            const now = new Date().toLocaleTimeString();
            const checkEntries = Object.entries(check.checks);
            if (checkEntries.length > 0) {
                riskTbody.innerHTML = checkEntries.map(([name, c]) => {
                    const statusText = c.passed ? 'OK' : (c.severity === 'CRITICAL' ? 'CRITICAL' : 'BREACHED');
                    const statusColor = c.passed ? 'var(--accent)' : (c.severity === 'CRITICAL' ? 'var(--red)' : 'var(--orange)');
                    const bgColor = c.passed ? 'rgba(0,200,83,0.15)' : (c.severity === 'CRITICAL' ? 'rgba(239,68,68,0.15)' : 'rgba(255,165,0,0.15)');
                    return `<tr>
                        <td>${name.replace(/_/g, ' ').replace(/\b\w/g, l => l.toUpperCase())}</td>
                        <td style="color:${c.passed ? 'var(--accent)' : 'var(--red)'}">${c.current != null ? (c.current * 100).toFixed(2) + '%' : '-'}</td>
                        <td>${c.limit != null ? (c.limit * 100).toFixed(2) + '%' : '-'}</td>
                        <td><span style="padding:2px 8px;border-radius:100px;font-size:11px;font-weight:600;background:${bgColor};color:${statusColor}">${statusText}</span></td>
                        <td>${now}</td>
                    </tr>`;
                }).join('');
            } else {
                riskTbody.innerHTML = '<tr><td colspan="5" class="table-empty">No risk checks available</td></tr>';
            }
        }
    } catch (e) {}

    // Load risk analytics
    try {
        const analytics = await apiGet('/api/v1/risk/analytics');
        const fmtPct = (v) => v != null ? (v * 100).toFixed(2) + '%' : '—';
        const fmtNum = (v, d) => v != null ? Number(v).toFixed(d || 2) : '—';

        const setVal = (id, val) => {
            const el = document.getElementById(id);
            if (el) el.textContent = val;
        };

        setVal('risk-var-95', fmtPct(analytics.var_95));
        setVal('risk-var-99', fmtPct(analytics.var_99));
        setVal('risk-cvar-95', fmtPct(analytics.cvar_95));
        setVal('risk-cvar-99', fmtPct(analytics.cvar_99));
        setVal('risk-sharpe', fmtNum(analytics.sharpe_ratio));
        setVal('risk-sortino', fmtNum(analytics.sortino_ratio));
        setVal('risk-drawdown', fmtPct(analytics.current_drawdown));
        setVal('risk-return-count', analytics.return_stats ? analytics.return_stats.count : '—');

        // Color-code VaR/CVaR values
        ['risk-var-95', 'risk-var-99', 'risk-cvar-95', 'risk-cvar-99'].forEach(id => {
            const el = document.getElementById(id);
            if (el && el.textContent !== '—') {
                const val = parseFloat(el.textContent);
                if (val < -5) el.style.color = 'var(--red)';
                else if (val < -2) el.style.color = 'var(--orange)';
                else el.style.color = 'var(--accent)';
            }
        });

        // --- Daily Risk Score ---
        const dailyScore = analytics.daily_risk_score != null ? analytics.daily_risk_score : 0.5;
        const scoreEl = document.getElementById('risk-daily-score');
        if (scoreEl) {
            const pct = Math.round((1 - dailyScore) * 100); // Invert: lower risk = better score
            scoreEl.textContent = pct;
            const arc = document.getElementById('risk-daily-arc');
            if (arc) {
                const circumference = 2 * Math.PI * 52;
                const offset = circumference * dailyScore;
                arc.style.strokeDasharray = circumference;
                arc.style.strokeDashoffset = offset;
                arc.style.stroke = pct >= 70 ? 'var(--green)' : pct >= 40 ? 'var(--yellow)' : 'var(--red)';
            }
        }
        const levelEl = document.getElementById('risk-daily-level');
        if (levelEl) {
            const level = analytics.risk_level || 'moderate';
            levelEl.textContent = level.charAt(0).toUpperCase() + level.slice(1);
        }
        const breachesEl2 = document.getElementById('risk-daily-breaches');
        if (breachesEl2) breachesEl2.textContent = analytics.n_breaches || 0;

        // --- Leverage ---
        const leverage = analytics.leverage_current || 0;
        const maxLeverage = analytics.leverage_max || 3;
        const levEl = document.getElementById('risk-leverage-current');
        if (levEl) levEl.textContent = leverage.toFixed(2) + 'x';
        const levBar = document.getElementById('risk-leverage-bar');
        if (levBar) {
            const pct = maxLeverage > 0 ? Math.min(leverage / maxLeverage * 100, 100) : 0;
            levBar.style.width = pct + '%';
        }
        const maxLabel = document.getElementById('risk-leverage-max-label');
        if (maxLabel) maxLabel.textContent = maxLeverage.toFixed(1) + 'x';
        const usedEl = document.getElementById('risk-leverage-used');
        if (usedEl) usedEl.textContent = leverage.toFixed(2) + 'x';
        const availEl = document.getElementById('risk-leverage-avail');
        if (availEl) availEl.textContent = Math.max(0, maxLeverage - leverage).toFixed(2) + 'x';

        // --- Correlation ---
        const corrBody = document.getElementById('risk-correlation-body');
        if (corrBody && analytics.correlations && analytics.correlations.length > 0) {
            corrBody.innerHTML = analytics.correlations.map(c => {
                const val = c.value || 0;
                const barWidth = Math.abs(val) * 100;
                const color = val > 0.5 ? 'var(--red)' : val > 0.3 ? 'var(--yellow)' : val < -0.3 ? 'var(--green)' : '#818cf8';
                return `<div class="risk-correlation-item">
                    <span class="risk-correlation-pair">${c.pair || c.assets || '-'}</span>
                    <div class="risk-correlation-bar-bg">
                        <div class="risk-correlation-bar" style="width:${barWidth}%;background:${color};"></div>
                    </div>
                    <span class="risk-correlation-value" style="color:${color}">${val.toFixed(2)}</span>
                </div>`;
            }).join('');
        } else if (corrBody) {
            corrBody.innerHTML = '<div class="risk-correlation-empty">No correlation data available</div>';
        }
    } catch (e) {
        console.warn('Risk analytics unavailable:', e);
    }

    // Load RiskEngine metrics (stress tests, risk parity)
    try {
        const engineMetrics = await apiGet('/api/v1/engine/metrics');
        if (!engineMetrics) return;

        // Populate stress test table
        if (engineMetrics.stress_tests && engineMetrics.stress_tests.length > 0) {
            const tbody = document.getElementById('risk-stress-tbody');
            if (tbody) {
                tbody.innerHTML = engineMetrics.stress_tests.map(s => `
                    <tr>
                        <td>${s.scenario_name || '-'}</td>
                        <td style="color:${s.total_impact < 0 ? 'var(--red)' : 'var(--accent)'}">${s.total_impact != null ? s.total_impact.toFixed(2) + '%' : '-'}</td>
                        <td style="color:${s.max_drawdown < 0 ? 'var(--red)' : 'var(--accent)'}">${s.max_drawdown != null ? (s.max_drawdown * 100).toFixed(2) + '%' : '-'}</td>
                        <td>${s.var_95 != null ? (s.var_95 * 100).toFixed(2) + '%' : '-'}</td>
                        <td>${s.recovery_days != null ? s.recovery_days : '-'}</td>
                    </tr>
                `).join('');
            }
        }

        // Populate risk parity weights table
        if (engineMetrics.risk_parity_weights && Object.keys(engineMetrics.risk_parity_weights).length > 0) {
            const tbody = document.getElementById('risk-parity-tbody');
            if (tbody) {
                const weights = engineMetrics.risk_parity_weights;
                const entries = Object.entries(weights);
                const totalRisk = entries.reduce((sum, [_, w]) => sum + Math.abs(w), 0);
                tbody.innerHTML = entries.map(([asset, weight]) => {
                    const riskContrib = totalRisk > 0 ? (Math.abs(weight) / totalRisk * 100) : 0;
                    const volEstimate = Math.abs(weight) * 0.2;
                    return `
                        <tr>
                            <td><strong>${asset}</strong></td>
                            <td>${(weight * 100).toFixed(2)}%</td>
                            <td>${riskContrib.toFixed(1)}%</td>
                            <td>${(volEstimate * 100).toFixed(2)}%</td>
                        </tr>
                    `;
                }).join('');
            }
        }
    } catch (e) {
        console.warn('Engine metrics unavailable:', e);
    }
}

// ============================================================
// SYSTEM CONTROL
// ============================================================

async function loadControlData() {
    try {
        const data = await apiGet('/api/v1/control/status');
        const ks = data.kill_switch || {};
        const rg = data.risk_governor || {};

        // System status
        const sysHalted = data.system_halted;
        document.getElementById('control-system-status').textContent = sysHalted ? '⚠ HALTED' : '✅ Running';
        document.getElementById('control-system-status').style.color = sysHalted ? '#ff4757' : '#2ed573';

        // Trading status
        const tradingHalted = rg.trading_halted;
        document.getElementById('control-trading-status').textContent = tradingHalted ? '⚠ Halted' : '✅ Active';
        document.getElementById('control-trading-status').style.color = tradingHalted ? '#ff4757' : '#2ed573';

        // Uptime
        const uptime = data.uptime_seconds;
        if (uptime != null) {
            const h = Math.floor(uptime / 3600);
            const m = Math.floor((uptime % 3600) / 60);
            const s = Math.floor(uptime % 60);
            document.getElementById('control-uptime').textContent = h + 'h ' + m + 'm ' + s + 's';
        } else {
            document.getElementById('control-uptime').textContent = '—';
        }

        // Active strategies
        document.getElementById('control-strategies').textContent = data.n_active_strategies ?? '—';

        // Open positions
        document.getElementById('control-open-positions').textContent = data.n_open_positions ?? '—';

        // Kill switch state
        const ksState = ks.state || 'armed';
        document.getElementById('control-ks-state').textContent = ksState.charAt(0).toUpperCase() + ksState.slice(1);
        document.getElementById('control-ks-state').style.color = ksState === 'armed' ? '#2ed573' : '#ff4757';

        // Kill switch trigger
        document.getElementById('control-ks-trigger').textContent = ks.trigger || ks.trigger_reason || '—';

        // Human restart required
        const reqHuman = ks.require_human_restart;
        document.getElementById('control-human-restart').textContent = reqHuman ? 'Yes' : 'No';
    } catch (e) {
        console.warn('loadControlData error:', e);
    }

    // Load kill switch history
    try {
        const history = await apiGet('/api/v1/control/kill-switch/history');
        const tbody = document.getElementById('control-history-body');
        if (!tbody) return;
        if (!history || history.length === 0) {
            tbody.innerHTML = '<tr><td colspan="4" class="empty-state">No kill switch activations recorded</td></tr>';
            return;
        }
        tbody.innerHTML = history.map(function(entry) {
            const ts = entry.triggered_at
                ? new Date(entry.triggered_at * 1000).toLocaleString()
                : '—';
            const trigger = entry.trigger || '—';
            const reason = entry.reason || '—';
            const states = entry.state_history ? entry.state_history.join(' → ') : '—';
            return '<tr><td>' + ts + '</td><td>' + trigger + '</td><td>' + reason + '</td><td>' + states + '</td></tr>';
        }).join('');
    } catch (e) {
        console.warn('loadKillSwitchHistory error:', e);
    }
}

async function triggerKillSwitch() {
    if (!confirm('Are you sure you want to trigger the KILL SWITCH? This will halt all trading immediately.')) return;
    try {
        const data = await apiPost('/api/v1/control/kill-switch/trigger', {});
        showNotification(data.message || 'Kill switch triggered successfully');
        loadControlData();
    } catch (e) {
        showNotification('Failed to trigger kill switch');
    }
}

async function restartEngine() {
    if (!confirm('Restart the trading engine? This will re-initialize all components.')) return;
    try {
        const data = await apiPost('/api/v1/control/kill-switch/restart', {});
        showNotification(data.message || 'Engine restart initiated');
        loadControlData();
    } catch (e) {
        showNotification('Failed to restart engine');
    }
}

async function resumeTrading() {
    if (!confirm('Resume trading operations?')) return;
    try {
        const data = await apiPost('/api/v1/control/resume-trading', {});
        showNotification(data.message || 'Trading resumed');
        loadControlData();
    } catch (e) {
        showNotification('Failed to resume trading');
    }
}

// ============================================================
// ALERTS
// ============================================================

async function loadAlertsData() {
    try {
        const summary = await apiGet('/api/v1/alerts/summary');
        document.getElementById('alerts-total').textContent = summary.total_alerts ?? '—';
        document.getElementById('alerts-critical').textContent = summary.severity_breakdown?.critical ?? '0';
        document.getElementById('alerts-high').textContent = summary.severity_breakdown?.high ?? '0';
        document.getElementById('alerts-warning').textContent = summary.severity_breakdown?.warning ?? '0';
        document.getElementById('alerts-info').textContent = summary.severity_breakdown?.info ?? '0';
        document.getElementById('alerts-debug').textContent = summary.severity_breakdown?.debug ?? '0';
    } catch (e) {}

    try {
        const alerts = await apiGet('/api/v1/alerts');
        const tbody = document.getElementById('alerts-tbody');
        if (alerts && alerts.alerts && alerts.alerts.length > 0) {
            tbody.innerHTML = alerts.alerts.map(a => {
                var sevColor;
                switch (a.severity) {
                    case 'critical': sevColor = '#ff4757'; break;
                    case 'high': sevColor = '#ff6b81'; break;
                    case 'warning': sevColor = '#ffa502'; break;
                    case 'info': sevColor = '#2ed573'; break;
                    case 'debug': sevColor = '#747d8c'; break;
                    default: sevColor = '#747d8c';
                }
                return '<tr>' +
                    '<td>' + (a.title || '-') + '</td>' +
                    '<td style="max-width:300px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap" title="' + (a.message || '') + '">' + (a.message || '-') + '</td>' +
                    '<td><span style="padding:2px 8px;border-radius:100px;font-size:11px;font-weight:600;background:' + sevColor + '22;color:' + sevColor + '">' + (a.severity || '-') + '</span></td>' +
                    '<td>' + (a.source || '-') + '</td>' +
                    '<td>' + (a.component || '-') + '</td>' +
                    '<td>' + (a.timestamp ? new Date(a.timestamp).toLocaleString() : '-') + '</td>' +
                    '</tr>';
            }).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="6" class="empty-state">No alerts recorded.</td></tr>';
        }
    } catch (e) {}
}

// ============================================================
// ALERT CREATION
// ============================================================

function showCreateAlert() {
    const modal = document.getElementById('alert-modal');
    if (modal) {
        modal.classList.remove('hidden');
        document.getElementById('alert-title').value = '';
        document.getElementById('alert-message').value = '';
        document.getElementById('alert-severity').value = 'info';
        document.getElementById('alert-source').value = 'system';
        document.getElementById('alert-component').value = '';
    }
}

function closeAlertModal() {
    const modal = document.getElementById('alert-modal');
    if (modal) modal.classList.add('hidden');
}

async function createAlert(event) {
    event.preventDefault();
    const title = document.getElementById('alert-title').value.trim();
    const message = document.getElementById('alert-message').value.trim();
    const severity = document.getElementById('alert-severity').value;
    const source = document.getElementById('alert-source').value;
    const component = document.getElementById('alert-component').value.trim();

    if (!title) {
        alert('Please enter an alert title');
        return;
    }

    const payload = { title, message, severity, source };
    if (component) payload.component = component;

    try {
        const result = await apiPost('/api/v1/alerts/create', payload);
        if (result && result.alert) {
            alert('Alert created successfully!');
            closeAlertModal();
            loadAlertsData();
        } else {
            alert('Failed to create alert: ' + (result.message || 'Unknown error'));
        }
    } catch (e) {
        alert('Error creating alert: ' + (e.message || 'Unknown error'));
    }
}

// WEBHOOKS
// ============================================================

async function loadWebhooksData() {
    try {
        const status = await apiGet('/api/v1/webhooks/status');
        document.getElementById('webhooks-total').textContent = status.total_endpoints ?? '—';
        document.getElementById('webhooks-active').textContent = status.active_endpoints ?? '—';
        document.getElementById('webhooks-deliveries').textContent = status.total_deliveries ?? '—';
        document.getElementById('webhooks-failures').textContent = status.recent_failures ?? '—';
    } catch (e) {}

    try {
        const endpoints = await apiGet('/api/v1/webhooks/endpoints');
        const tbody = document.getElementById('webhooks-endpoints-tbody');
        if (endpoints && endpoints.length > 0) {
            tbody.innerHTML = endpoints.map(e => {
                var encodedUrl = encodeURIComponent(e.url);
                return '<tr>' +
                    '<td style="max-width:180px;overflow:hidden;text-overflow:ellipsis" title="' + (e.url || '') + '">' + (e.url || '-') + '</td>' +
                    '<td>' + ((e.event_types || []).join(', ') || '-') + '</td>' +
                    '<td>' + (e.description || '-') + '</td>' +
                    '<td>' + (e.retry_count ?? 3) + '</td>' +
                    '<td>' + (e.timeout_seconds ?? 10) + 's</td>' +
                    '<td><span style="color:' + (e.is_active ? 'var(--accent)' : 'var(--red)') + '">' + (e.is_active ? 'Active' : 'Inactive') + '</span></td>' +
                    '<td>' + (e.created_at ? new Date(e.created_at).toLocaleString() : '-') + '</td>' +
                    '<td>' +
                        '<button class="btn btn-sm" style="background:' + (e.is_active ? 'var(--red)' : 'var(--accent)') + '22;color:' + (e.is_active ? 'var(--red)' : 'var(--accent)') + ';border:1px solid currentColor;padding:2px 8px;border-radius:4px;cursor:pointer;font-size:11px" onclick="toggleWebhookEndpoint(\'' + encodedUrl + '\',' + (e.is_active ? 'false' : 'true') + ')">' + (e.is_active ? 'Deactivate' : 'Activate') + '</button>' +
                    '</td>' +
                '</tr>';
            }).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="8" class="empty-state">No webhook endpoints registered.</td></tr>';
        }
    } catch (e) {}

    try {
        const deliveries = await apiGet('/api/v1/webhooks/deliveries');
        const tbody = document.getElementById('webhooks-deliveries-tbody');
        if (deliveries && deliveries.length > 0) {
            tbody.innerHTML = deliveries.map(d => {
                var statusColor;
                switch (d.status) {
                    case 'delivered': statusColor = 'var(--accent)'; break;
                    case 'failed': statusColor = 'var(--red)'; break;
                    case 'retrying': statusColor = '#ffa502'; break;
                    case 'pending': statusColor = '#747d8c'; break;
                    default: statusColor = '#747d8c';
                }
                return '<tr>' +
                    '<td style="max-width:140px;overflow:hidden;text-overflow:ellipsis" title="' + (d.endpoint_url || '') + '">' + (d.endpoint_url || '-') + '</td>' +
                    '<td>' + (d.event_type || '-') + '</td>' +
                    '<td><span style="padding:2px 8px;border-radius:100px;font-size:11px;font-weight:600;background:' + statusColor + '22;color:' + statusColor + '">' + (d.status || '-') + '</span></td>' +
                    '<td>' + (d.status_code ?? '-') + '</td>' +
                    '<td>' + (d.attempt ?? '-') + '</td>' +
                    '<td style="max-width:150px;overflow:hidden;text-overflow:ellipsis" title="' + (d.error_message || '') + '">' + (d.error_message || '-') + '</td>' +
                    '<td>' + (d.timestamp ? new Date(d.timestamp).toLocaleString() : '-') + '</td>' +
                '</tr>';
            }).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="7" class="empty-state">No deliveries yet.</td></tr>';
        }
    } catch (e) {}
}

async function toggleWebhookEndpoint(url, makeActive) {
    try {
        await apiPut('/api/v1/webhooks/endpoints/' + encodeURIComponent(url), { is_active: makeActive });
        loadWebhooksData();
    } catch (e) {
        showNotification('Failed to toggle webhook endpoint');
    }
}

// ============================================================
// BILLING
// ============================================================

async function loadBillingData() {
    // Load billing status
    try {
        const status = await apiGet('/api/v1/billing/status');
        document.getElementById('bill-plan').textContent = (status.tier_breakdown ? Object.keys(status.tier_breakdown).join(', ') : '—') || '—';
        document.getElementById('bill-status').textContent = status.active_subscriptions > 0 ? 'Active' : 'Inactive';
        document.getElementById('bill-next').textContent = '—';
        document.getElementById('bill-cost').textContent = status.total_subscriptions ? '$' + status.total_subscriptions : '—';
    } catch (e) {}

    // Load subscription tiers comparison
    try {
        const tiers = await apiGet('/api/v1/billing/tiers');
        const tbody = document.getElementById('billing-tbody');
        if (tiers && tiers.length > 0 && tbody) {
            // Build feature matrix
            const allFeatures = new Set();
            tiers.forEach(t => {
                if (t.features) Object.keys(t.features).forEach(f => allFeatures.add(f));
            });
            const featureList = Array.from(allFeatures);

            // Set current plan badge
            const currentTier = tiers[0]?.tier || 'free';
            document.getElementById('bill-plan').textContent = currentTier.charAt(0).toUpperCase() + currentTier.slice(1);

            // Build comparison table rows
            tbody.innerHTML = featureList.map(feature => {
                const featureLabel = feature.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
                return `
                    <tr>
                        <td>${featureLabel}</td>
                        ${tiers.map(t => {
                            const val = t.features?.[feature];
                            const isAvailable = val === true || val === 'true' || val === 1;
                            const isValue = typeof val === 'number' || typeof val === 'string';
                            return `<td class="tier-col ${t.tier}">${
                                isAvailable ? '<i class="fas fa-check tier-check"></i>' :
                                isValue ? val :
                                '<i class="fas fa-times tier-cross"></i>'
                            }</td>`;
                        }).join('')}
                    </tr>
                `;
            }).join('');

            // Add price row at bottom
            const priceRow = document.createElement('tr');
            priceRow.innerHTML = `<td><strong>Price</strong></td>${tiers.map(t =>
                `<td class="tier-col ${t.tier}"><strong>${t.price_monthly ? '$' + t.price_monthly + '/mo' : 'Free'}</strong></td>`
            ).join('')}`;
            tbody.appendChild(priceRow);
        }
    } catch (e) {}

    // Load crypto payment pricing
    try {
        await updateCryptoPricing();
    } catch (e) {}
}

// Billing History
async function loadBillingHistory() {
    const tbody = document.getElementById('billing-tbody');
    if (!tbody) return;
    // Placeholder - in production this would fetch from a billing history endpoint
    tbody.innerHTML = `
        <tr>
            <td>${new Date().toLocaleDateString()}</td>
            <td>Current subscription period</td>
            <td>—</td>
            <td>Crypto</td>
            <td><span class="status-badge active">Active</span></td>
        </tr>
        <tr>
            <td colspan="5" class="empty-state">Full billing history coming soon</td>
        </tr>
    `;
}

// Upgrade Modal (placeholder)
function showUpgradeModal() {
    showNotification('Upgrade flow coming soon. Please contact sales@tradingbot.com');
}

function showBillingHistory() {
    loadBillingHistory();
    document.getElementById('billing-table')?.scrollIntoView({ behavior: 'smooth' });
}

// ============================================================
// CRYPTO PAYMENT GATEWAY
// ============================================================

// Crypto pricing data (updated from API)
let cryptoPricingData = null;
let currentCryptoPayment = null;

async function updateCryptoPricing() {
    const plan = document.getElementById('crypto-plan')?.value || 'pro';
    const currency = document.getElementById('crypto-currency')?.value || 'USDT';

    try {
        const pricing = await apiGet('/api/v1/billing/crypto/pricing');
        if (pricing && pricing.length > 0) {
            cryptoPricingData = pricing;
            // Update pricing table
            const tbody = document.getElementById('crypto-pricing-tbody');
            if (tbody) {
                tbody.innerHTML = pricing.map(t => {
                    const usdt = t.prices?.USDT || '--';
                    const usdc = t.prices?.USDC || '--';
                    const bnb = t.prices?.BNB || '--';
                    return `<tr>
                        <td><strong>${t.tier?.charAt(0).toUpperCase() + t.tier?.slice(1) || '--'}</strong></td>
                        <td>$${t.usd_price?.toFixed(2) || '--'}</td>
                        <td>${typeof usdt === 'number' ? usdt.toFixed(6) : usdt}</td>
                        <td>${typeof usdc === 'number' ? usdc.toFixed(6) : usdc}</td>
                        <td>${typeof bnb === 'number' ? bnb.toFixed(6) : bnb}</td>
                    </tr>`;
                }).join('');
            }
        }
    } catch (e) {
        // Use fallback pricing
        const fallback = { 'starter': 29, 'pro': 99, 'enterprise': 299 };
        const rates = { 'USDT': 1, 'USDC': 1, 'BNB': 0.0035 };
        const tbody = document.getElementById('crypto-pricing-tbody');
        if (tbody) {
            tbody.innerHTML = Object.entries(fallback).map(([tier, usd]) => {
                const rate = rates[currency] || 1;
                const amount = (usd / rate).toFixed(6);
                return `<tr>
                    <td><strong>${tier.charAt(0).toUpperCase() + tier.slice(1)}</strong></td>
                    <td>$${usd.toFixed(2)}</td>
                    <td colspan="3">${amount} ${currency}</td>
                </tr>`;
            }).join('');
        }
    }

    // Update amount display
    updateCryptoAmountDisplay(plan, currency);
}

function updateCryptoAmountDisplay(plan, currency) {
    const pricing = {
        'starter': { 'USDT': 29, 'USDC': 29, 'BNB': 0.0085 },
        'pro': { 'USDT': 99, 'USDC': 99, 'BNB': 0.029 },
        'enterprise': { 'USDT': 299, 'USDC': 299, 'BNB': 0.088 }
    };
    const amount = pricing[plan]?.[currency];
    const display = document.getElementById('crypto-amount-display');
    if (display && amount != null) {
        display.textContent = `${amount.toFixed(6)} ${currency}`;
    }
}

function toggleCryptoMethod() {
    const method = document.getElementById('crypto-method')?.value;
    const networkGroup = document.getElementById('crypto-network-group');
    const exchangeGroup = document.getElementById('crypto-exchange-group');
    if (method === 'exchange') {
        networkGroup?.classList.add('hidden');
        exchangeGroup?.classList.remove('hidden');
    } else {
        networkGroup?.classList.remove('hidden');
        exchangeGroup?.classList.add('hidden');
    }
}

async function initiateCryptoPayment() {
    const btn = document.getElementById('crypto-pay-btn');
    btn.disabled = true;
    btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Generating...';

    try {
        const plan = document.getElementById('crypto-plan')?.value || 'pro';
        const currency = document.getElementById('crypto-currency')?.value || 'USDT';
        const method = document.getElementById('crypto-method')?.value || 'onchain';
        const network = document.getElementById('crypto-network')?.value || 'bep20';
        const exchange = document.getElementById('crypto-exchange')?.value || 'binance';
        const duration = parseInt(document.getElementById('crypto-duration')?.value) || 30;

        const payload = {
            user_id: currentUser?.id || 'user_demo',
            tier: plan,
            currency: currency,
            method: method,
            network: method === 'onchain' ? network : null,
            exchange: method === 'exchange' ? exchange : null,
            duration_days: duration
        };

        const result = await apiPost('/api/v1/billing/crypto/payment', payload);
        if (result) {
            currentCryptoPayment = result;
            showCryptoPaymentDetails(result);
            showNotification('Payment generated! Send the exact amount to complete.', 'success');
        }
    } catch (e) {
        showNotification('Error generating payment: ' + (e.message || 'Unknown error'), 'error');
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-coins"></i> Generate Payment';
    }
}

function showCryptoPaymentDetails(payment) {
    const details = document.getElementById('crypto-payment-details');
    if (!details) return;
    details.classList.remove('hidden');

    document.getElementById('crypto-payment-id').textContent = payment.payment_id || '--';
    document.getElementById('crypto-payment-plan').textContent = payment.tier || '--';
    document.getElementById('crypto-payment-amount').textContent = payment.amount != null ? `${payment.amount.toFixed(6)} ${payment.currency}` : '--';
    document.getElementById('crypto-payment-created').textContent = payment.created_at ? new Date(payment.created_at).toLocaleString() : '--';
    document.getElementById('crypto-payment-expires').textContent = payment.expires_at ? new Date(payment.expires_at).toLocaleString() : '--';

    const statusEl = document.getElementById('crypto-payment-status');
    if (statusEl) {
        statusEl.textContent = payment.status || 'pending';
        statusEl.className = 'status-badge ' + (payment.status === 'confirmed' ? 'success' : 'pending');
    }

    // Show on-chain or exchange details
    const onchainDetails = document.getElementById('crypto-onchain-details');
    const exchangeDetails = document.getElementById('crypto-exchange-details');
    const qrSection = document.getElementById('crypto-qr-section');

    if (payment.method === 'onchain') {
        onchainDetails?.classList.remove('hidden');
        exchangeDetails?.classList.add('hidden');
        const addrEl = document.getElementById('crypto-wallet-address');
        if (addrEl) addrEl.textContent = payment.wallet_address || '--';
        const netEl = document.getElementById('crypto-payment-network');
        if (netEl) netEl.textContent = payment.network?.toUpperCase() || 'BEP-20';
        qrSection?.classList.remove('hidden');
    } else {
        onchainDetails?.classList.add('hidden');
        exchangeDetails?.classList.remove('hidden');
        qrSection?.classList.add('hidden');
        const exchEl = document.getElementById('crypto-payment-exchange');
        if (exchEl) exchEl.textContent = payment.exchange || '--';
        const sendEl = document.getElementById('crypto-send-amount');
        if (sendEl) sendEl.textContent = payment.amount != null ? `${payment.amount.toFixed(6)} ${payment.currency}` : '--';
    }
}

async function confirmCryptoPayment() {
    if (!currentCryptoPayment) {
        showNotification('No active payment to confirm', 'error');
        return;
    }

    const txHash = prompt('Enter the transaction hash (TX ID) from your wallet or exchange:');
    if (!txHash) return;

    const btn = document.getElementById('crypto-confirm-btn');
    btn.disabled = true;
    btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Confirming...';

    try {
        const result = await apiPost('/api/v1/billing/crypto/confirm', {
            payment_id: currentCryptoPayment.payment_id,
            tx_hash: txHash
        });
        if (result) {
            currentCryptoPayment = result;
            showCryptoPaymentDetails(result);
            showNotification('Payment confirmed! Your subscription is now active.', 'success');
            loadBillingData();
        }
    } catch (e) {
        showNotification('Error confirming payment: ' + (e.message || 'Unknown error'), 'error');
    } finally {
        btn.disabled = false;
        btn.innerHTML = '<i class="fas fa-check-circle"></i> Confirm Payment';
    }
}

async function checkCryptoPaymentStatus() {
    if (!currentCryptoPayment) {
        showNotification('No active payment', 'error');
        return;
    }

    try {
        const status = await apiGet(`/api/v1/billing/crypto/status/${currentCryptoPayment.payment_id}`);
        if (status) {
            const msgEl = document.getElementById('crypto-payment-message');
            if (msgEl) {
                msgEl.innerHTML = `<span style="color:${status.status === 'confirmed' ? 'var(--success)' : 'var(--warning)'}">
                    <i class="fas ${status.status === 'confirmed' ? 'fa-check-circle' : 'fa-clock'}"></i>
                    Status: ${status.status}${status.confirmations ? ` (${status.confirmations} confirmations)` : ''}
                </span>`;
            }
            if (status.status === 'confirmed') {
                currentCryptoPayment.status = 'confirmed';
                showCryptoPaymentDetails(currentCryptoPayment);
                showNotification('Payment is confirmed!', 'success');
                loadBillingData();
            }
        }
    } catch (e) {
        showNotification('Error checking status', 'error');
    }
}

function copyWalletAddress() {
    const addr = document.getElementById('crypto-wallet-address')?.textContent;
    if (addr && addr !== '--') {
        navigator.clipboard.writeText(addr).then(() => {
            showNotification('Wallet address copied!', 'success');
        }).catch(() => {
            // Fallback
            const textarea = document.createElement('textarea');
            textarea.value = addr;
            document.body.appendChild(textarea);
            textarea.select();
            document.execCommand('copy');
            document.body.removeChild(textarea);
            showNotification('Wallet address copied!', 'success');
        });
    }
}

// ============================================================
// PUBLIC API
// ============================================================

async function loadPublicData() {
    try {
        const health = await apiGet('/api/v1/public/health');
        document.getElementById('public-health').textContent = health.rating || (health.composite_score != null ? Math.round(health.composite_score) : '—');
    } catch (e) {}

    try {
        const whale = await apiGet('/api/v1/public/whale/alerts');
        document.getElementById('public-whale').textContent = (whale && whale.length > 0) ? whale.length : '0';
        const tbody = document.getElementById('public-whale-tbody');
        if (whale && whale.length > 0) {
            tbody.innerHTML = whale.map(a => {
                const time = a.timestamp ? new Date(a.timestamp).toLocaleString() : '-';
                const fromAddr = a.from_address ? a.from_address.substring(0, 10) + '...' : '-';
                const toAddr = a.to_address ? a.to_address.substring(0, 10) + '...' : '-';
                return `
                <tr>
                    <td>${a.token || '-'}</td>
                    <td>${a.alert_type || '-'}</td>
                    <td>${a.amount_usd ? '$' + Number(a.amount_usd).toLocaleString() : '-'}</td>
                    <td>${a.chain || '-'}</td>
                    <td title="${a.from_address || ''}">${fromAddr}</td>
                    <td title="${a.to_address || ''}">${toAddr}</td>
                    <td>${time}</td>
                </tr>`;
            }).join('');
        }
    } catch (e) {}

    try {
        const news = await apiGet('/api/v1/public/news/headlines');
        document.getElementById('public-news').textContent = (news && news.length > 0) ? news.length : '0';
        const tbody = document.getElementById('public-news-tbody');
        if (news && news.length > 0) {
            tbody.innerHTML = news.map(h => {
                const symbols = h.symbols && h.symbols.length > 0 ? h.symbols.join(', ') : '-';
                const sentLabel = h.sentiment != null ? (h.sentiment > 0.1 ? '🟢 Positive' : h.sentiment < -0.1 ? '🔴 Negative' : '⚪ Neutral') : '-';
                const relevance = h.relevance_score != null ? (h.relevance_score * 100).toFixed(0) + '%' : '-';
                return `
                <tr>
                    <td title="${h.title || ''}">${h.title || '-'}</td>
                    <td>${symbols}</td>
                    <td>${sentLabel}</td>
                    <td>${relevance}</td>
                    <td>${h.source || '-'}</td>
                </tr>`;
            }).join('');
        }
    } catch (e) {}
}

// ============================================================
// CSV EXPORT UTILITY
// ============================================================

function exportTableToCSV(tableId, filename) {
    const table = document.getElementById(tableId);
    if (!table) return;
    const rows = table.querySelectorAll('tr');
    const csv = [];
    for (const row of rows) {
        const cols = row.querySelectorAll('th, td');
        const vals = Array.from(cols).map(c => {
            let text = c.innerText.trim().replace(/,/g, ' ').replace(/\s+/g, ' ');
            // Remove emoji characters for cleaner CSV
            text = text.replace(/[🟢🔴⚪]/g, '').trim();
            return `"${text}"`;
        });
        csv.push(vals.join(','));
    }
    const blob = new Blob([csv.join('\n')], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.click();
    URL.revokeObjectURL(link.href);
}

function exportDataAsCSV(data, columns, filename) {
    if (!data || data.length === 0) return;
    const header = columns.map(c => `"${c.label}"`).join(',');
    const rows = data.map(item => {
        return columns.map(c => {
            let val = c.accessor(item);
            if (val == null) val = '';
            val = String(val).replace(/,/g, ' ').replace(/[🟢🔴⚪]/g, '').trim();
            return `"${val}"`;
        }).join(',');
    });
    const csv = [header, ...rows].join('\n');
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' });
    const link = document.createElement('a');
    link.href = URL.createObjectURL(blob);
    link.download = filename;
    link.click();
    URL.revokeObjectURL(link.href);
}

// ============================================================
// INIT
// ============================================================

document.addEventListener('DOMContentLoaded', () => {
    if (accessToken) {
        showDashboard();
        connectWebSocket();
    }
});

// Close user menu on outside click
document.addEventListener('click', (e) => {
    const menu = document.getElementById('user-menu');
    const user = document.querySelector('.dash-user');
    if (menu && !menu.classList.contains('hidden') && !user.contains(e.target)) {
                menu.classList.add('hidden');
            }
        });
        
        // ============================================================
        // Keyboard Shortcuts
        // ============================================================
        
        document.addEventListener('keydown', function(e) {
            // Ctrl+1 through Ctrl+9 for tab navigation
            if (e.ctrlKey && e.key >= '1' && e.key <= '9') {
                e.preventDefault();
                var tabs = ['overview', 'markets', 'predictions', 'model-perf', 'portfolio', 'positions', 'risk', 'strategies', 'chart'];
                var idx = parseInt(e.key) - 1;
                if (idx < tabs.length) switchTab(tabs[idx]);
                return;
            }
            // Escape to close modals and menus
            if (e.key === 'Escape') {
                document.querySelectorAll('.modal-overlay:not(.hidden)').forEach(function(m) { m.classList.add('hidden'); });
                var userMenu = document.getElementById('user-menu');
                if (userMenu && !userMenu.classList.contains('hidden')) userMenu.classList.add('hidden');
                return;
            }
            // Skip shortcuts when typing in input fields
            if (e.target.tagName === 'INPUT' || e.target.tagName === 'TEXTAREA' || e.target.tagName === 'SELECT') return;
            // 'r' to refresh current tab data
            if (e.key === 'r' || e.key === 'R') {
                var tabName = currentTab;
                if (tabName) {
                    var fnName = 'load' + tabName.charAt(0).toUpperCase() + tabName.slice(1).replace(/-([a-z])/g, function(g) { return g[1].toUpperCase(); }) + 'Data';
                    if (typeof window[fnName] === 'function') {
                        window[fnName]();
                        showNotification('Refreshed ' + tabName, 'info');
                    } else if (tabName === 'chart') {
                        reconnectChart();
                        showNotification('Chart refreshed', 'info');
                    } else if (tabName === 'overview') {
                        loadOverviewData();
                        showNotification('Overview refreshed', 'info');
                    }
                }
                return;
            }
            // 'o' to open order form (focus symbol input)
            if (e.key === 'o' || e.key === 'O') {
                if (currentTab !== 'orders') switchTab('orders');
                setTimeout(function() {
                    var symInput = document.getElementById('order-symbol');
                    if (symInput) symInput.focus();
                }, 100);
                return;
            }
            // 'c' to focus chart search
            if (e.key === 'c' || e.key === 'C') {
                if (currentTab !== 'chart') switchTab('chart');
                setTimeout(function() {
                    var searchInput = document.getElementById('chart-symbol-search');
                    if (searchInput) searchInput.focus();
                }, 100);
                return;
            }
            // '?' to show keyboard shortcuts help
            if (e.key === '?') {
                showNotification('Shortcuts: Ctrl+1-9 = tabs, Esc = close, R = refresh, O = orders, C = chart, ? = help', 'info');
                return;
            }
        });
        
        // =============================================================================
        // Live Candlestick Chart (TradingView Lightweight Charts + Binance WebSocket)
        // =============================================================================

let chart = null;
let candleSeries = null;
let volumeSeries = null;
let smaLine = null;
let emaLine = null;
let bollingerTop = null;
let bollingerMiddle = null;
let bollingerBottom = null;
let binanceWs = null;
let chartInitialized = false;
let currentSymbol = 'BTCUSDT';
let currentInterval = '1m';
let lastCandleTime = 0;
let pendingCandle = null;

// Chart data endpoints — proxied through backend
function getChartDataUrl(symbol, interval, limit) {
    return `/api/v1/markets/chart-data?symbol=${encodeURIComponent(symbol)}&timeframe=${interval}&limit=${limit}`;
}

async function initChart() {
    if (chartInitialized) return;
    
    const container = document.getElementById('tv-chart');
    if (!container || container.offsetParent === null) {
        // Chart tab not visible yet, wait
        setTimeout(initChart, 500);
        return;
    }

    // Create chart
    chart = LightweightCharts.createChart(container, {
        layout: {
            background: { type: 'solid', color: '#1a1d2e' },
            textColor: '#8a8fa8',
            fontSize: 11,
            fontFamily: 'JetBrains Mono, monospace',
        },
        grid: {
            vertLines: { color: '#252840' },
            horzLines: { color: '#252840' },
        },
        crosshair: {
            mode: LightweightCharts.CrosshairMode.Normal,
            vertLine: { color: '#6b6f8c', width: 1, style: LightweightCharts.LineStyle.Dashed, labelBackgroundColor: '#3b3f5c' },
            horzLine: { color: '#6b6f8c', width: 1, style: LightweightCharts.LineStyle.Dashed, labelBackgroundColor: '#3b3f5c' },
        },
        rightPriceScale: {
            borderColor: '#2a2d45',
            scaleMargins: { top: 0.05, bottom: 0.25 },
        },
        timeScale: {
            borderColor: '#2a2d45',
            timeVisible: true,
            secondsVisible: false,
            barSpacing: 8,
        },
        handleScroll: true,
        handleScale: true,
    });

    // Candle series
    candleSeries = chart.addCandlestickSeries({
        upColor: '#22c55e',
        downColor: '#ef4444',
        borderUpColor: '#22c55e',
        borderDownColor: '#ef4444',
        wickUpColor: '#22c55e',
        wickDownColor: '#ef4444',
    });

    // Volume series
    volumeSeries = chart.addHistogramSeries({
        priceFormat: { type: 'volume' },
        priceScaleId: 'volume',
    });
    chart.priceScale('volume').applyOptions({
        scaleMargins: { top: 0.85, bottom: 0 },
    });

    chartInitialized = true;
    
    // Load initial data and connect WebSocket
    await loadHistoricalData();
    connectBinanceWebSocket();
}

async function loadHistoricalData() {
    try {
        const response = await fetch(getChartDataUrl(currentSymbol, currentInterval, 200));
        const data = await response.json();
        
        if (!data || !data.candles) {
            console.error('No chart data returned from backend');
            return;
        }
        
        const candles = data.candles.map(k => ({
            time: Math.floor(k.timestamp / 1000),
            open: k.open,
            high: k.high,
            low: k.low,
            close: k.close,
        }));
        
        const volumes = data.candles.map(k => ({
            time: Math.floor(k.timestamp / 1000),
            value: k.volume,
            color: k.close >= k.open ? 'rgba(34,197,94,0.3)' : 'rgba(239,68,68,0.3)',
        }));
        
        candleSeries.setData(candles);
        volumeSeries.setData(volumes);
        
        // Update last candle time
        if (candles.length > 0) {
            lastCandleTime = candles[candles.length - 1].time;
        }
        
        // Update info panel with last candle
        if (candles.length > 0) {
            updateInfoPanel(candles[candles.length - 1]);
        }
        
    } catch (err) {
        console.error('Failed to load historical data:', err);
    }
}
function connectBinanceWebSocket() {
    // Close existing connection
    if (binanceWs) {
        binanceWs.close();
        binanceWs = null;
    }
    
    // Use the app's WebSocket for real-time chart updates
    // The backend subscribes to Binance streams and forwards them
    if (wsClient && wsClient.readyState === WebSocket.OPEN) {
        subscribeChannel('chart:' + currentSymbol.toLowerCase() + ':' + currentInterval);
        return;
    }
    
    // Fallback: poll the backend chart-data endpoint every 30s for live updates
    console.log('Chart WS not available, using polling fallback for', currentSymbol);
    if (chartPollInterval) clearInterval(chartPollInterval);
    chartPollInterval = setInterval(async () => {
        try {
            const response = await fetch(getChartDataUrl(currentSymbol, currentInterval, 5));
            const data = await response.json();
            if (data && data.candles && data.candles.length > 0) {
                const last = data.candles[data.candles.length - 1];
                const candle = {
                    time: Math.floor(last.timestamp / 1000),
                    open: last.open,
                    high: last.high,
                    low: last.low,
                    close: last.close,
                };
                if (candleSeries) candleSeries.update(candle);
                if (volumeSeries) {
                    volumeSeries.update({
                        time: candle.time,
                        value: last.volume,
                        color: last.close >= last.open ? 'rgba(34,197,94,0.3)' : 'rgba(239,68,68,0.3)',
                    });
                }
                updatePriceDisplay(candle.close, candle.open);
                updateInfoPanel(candle);
            }
        } catch (err) {
            console.error('Chart poll error:', err);
        }
    }, 30000);
}

function updatePriceDisplay(price, openPrice) {
    const priceEl = document.getElementById('chart-last-price');
    const changeEl = document.getElementById('chart-price-change');
    
    if (priceEl) {
        priceEl.textContent = price.toFixed(2);
        priceEl.className = 'price-value ' + (price >= openPrice ? 'up' : 'down');
    }
    
    if (changeEl && openPrice) {
        const change = price - openPrice;
        const changePct = (change / openPrice) * 100;
        changeEl.textContent = (change >= 0 ? '+' : '') + change.toFixed(2) + ' (' + (changePct >= 0 ? '+' : '') + changePct.toFixed(2) + '%)';
        changeEl.className = 'price-change ' + (change >= 0 ? 'up' : 'down');
    }
}

function updateInfoPanel(candle) {
    if (!candle) return;
    
    const setVal = (id, val, isUp) => {
        const el = document.getElementById(id);
        if (el) {
            el.textContent = val;
            el.className = 'info-value ' + (isUp !== undefined ? (isUp ? 'up' : 'down') : '');
        }
    };
    
    setVal('info-open', candle.open.toFixed(2));
    setVal('info-high', candle.high.toFixed(2), true);
    setVal('info-low', candle.low.toFixed(2), false);
    setVal('info-close', candle.close.toFixed(2), candle.close >= candle.open);
    
    const change = candle.close - candle.open;
    const changePct = (change / candle.open) * 100;
    setVal('info-change', (change >= 0 ? '+' : '') + change.toFixed(2) + ' (' + (changePct >= 0 ? '+' : '') + changePct.toFixed(2) + '%)', change >= 0);
}

function switchChartSymbol() {
    const sel = document.getElementById('chart-symbol');
    if (!sel) return;
    currentSymbol = sel.value;
    reconnectChart();
}

function switchChartInterval() {
    const sel = document.getElementById('chart-interval');
    if (!sel) return;
    currentInterval = sel.value;
    reconnectChart();
}

async function reconnectChart() {
    if (binanceWs) {
        binanceWs.close();
        binanceWs = null;
    }
    if (chartInitialized) {
        await loadHistoricalData();
        connectBinanceWebSocket();
    }
}

// ============================================================
// DRAWING TOOLS
// ============================================================

let activeDrawingTool = null;
let drawingStartPoint = null;
let drawingLines = [];
let drawingMarkers = [];

function activateDrawingTool(tool) {
    // Toggle off if same tool clicked
    if (activeDrawingTool === tool) {
        deactivateDrawingTool();
        return;
    }
    
    // Deactivate previous tool
    if (activeDrawingTool) {
        document.querySelectorAll('.chart-tool-btn[data-tool]').forEach(function(btn) {
            btn.classList.remove('active');
        });
    }
    
    activeDrawingTool = tool;
    drawingStartPoint = null;
    
    // Highlight active tool
    var btn = document.querySelector('.chart-tool-btn[data-tool="' + tool + '"]');
    if (btn) btn.classList.add('active');
    
    // Change cursor
    var container = document.getElementById('tv-chart');
    if (container) container.style.cursor = 'crosshair';
    
    showNotification('Drawing tool: ' + tool.charAt(0).toUpperCase() + tool.slice(1) + ' line — Click on chart to place');
}

function deactivateDrawingTool() {
    activeDrawingTool = null;
    drawingStartPoint = null;
    document.querySelectorAll('.chart-tool-btn[data-tool]').forEach(function(btn) {
        btn.classList.remove('active');
    });
    var container = document.getElementById('tv-chart');
    if (container) container.style.cursor = '';
}

function clearAllDrawings() {
    // Remove all drawing line series
    drawingLines.forEach(function(line) {
        if (chart) {
            try { chart.removeSeries(line); } catch(e) {}
        }
    });
    drawingLines = [];
    
    // Remove markers
    drawingMarkers = [];
    if (candleSeries) {
        candleSeries.setMarkers([]);
    }
    
    deactivateDrawingTool();
    showNotification('All drawings cleared');
}

function addDrawingLine(point1, point2, color, style) {
    if (!chart) return;
    
    var lineSeries = chart.addLineSeries({
        color: color || '#f59e0b',
        lineWidth: 2,
        lineStyle: style || 0,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
    });
    
    lineSeries.setData([
        { time: point1.time, value: point1.price },
        { time: point2.time, value: point2.price },
    ]);
    
    drawingLines.push(lineSeries);
    return lineSeries;
}

function addHorizontalLine(price, color) {
    if (!chart || !candleSeries) return;
    var data = candleSeries.data();
    if (data.length === 0) return;
    
    var lineSeries = chart.addLineSeries({
        color: color || '#f59e0b',
        lineWidth: 1,
        lineStyle: 2,
        priceLineVisible: false,
        lastValueVisible: false,
        crosshairMarkerVisible: false,
    });
    
    lineSeries.setData([
        { time: data[0].time, value: price },
        { time: data[data.length - 1].time, value: price },
    ]);
    
    drawingLines.push(lineSeries);
    return lineSeries;
}

function addVerticalLine(time, color) {
    if (!chart) return;
    
    // Use a marker for vertical lines
    if (candleSeries) {
        var marker = {
            time: time,
            position: 'aboveBar',
            color: color || '#f59e0b',
            shape: 'arrowDown',
            text: '',
        };
        drawingMarkers.push(marker);
        candleSeries.setMarkers(drawingMarkers);
    }
}

function addFibonacciRetracement(startPoint, endPoint) {
    if (!chart) return;
    
    var levels = [0, 0.236, 0.382, 0.5, 0.618, 0.786, 1];
    var priceDiff = endPoint.price - startPoint.price;
    var colors = ['#ef4444', '#f97316', '#f59e0b', '#22c55e', '#3b82f6', '#8b5cf6', '#ec4899'];
    
    levels.forEach(function(level, i) {
        var fibPrice = endPoint.price - priceDiff * level;
        var lineSeries = chart.addLineSeries({
            color: colors[i % colors.length],
            lineWidth: 1,
            lineStyle: 2,
            priceLineVisible: false,
            lastValueVisible: false,
            crosshairMarkerVisible: false,
        });
        
        var data = candleSeries ? candleSeries.data() : [];
        if (data.length > 0) {
            lineSeries.setData([
                { time: data[0].time, value: fibPrice },
                { time: data[data.length - 1].time, value: fibPrice },
            ]);
            drawingLines.push(lineSeries);
        }
    });
}

// ============================================================
// PATTERN DETECTION
// ============================================================

let patternDetectionActive = false;
let patternMarkers = [];

function togglePatternDetection(enabled) {
    patternDetectionActive = enabled;
    var statusEl = document.getElementById('pattern-status');
    var panelEl = document.getElementById('pattern-panel');
    
    if (statusEl) statusEl.textContent = enabled ? 'On' : 'Off';
    
    if (enabled) {
        detectChartPatterns();
        if (panelEl) panelEl.style.display = 'block';
    } else {
        // Clear pattern markers
        clearPatternMarkers();
        if (panelEl) panelEl.style.display = 'none';
    }
}

function clearPatternMarkers() {
    patternMarkers = [];
    if (candleSeries) {
        // Keep drawing markers, remove pattern markers
        candleSeries.setMarkers(drawingMarkers);
    }
}

function detectChartPatterns() {
    if (!candleSeries) return;
    var data = candleSeries.data();
    if (data.length < 40) {
        showNotification('Need at least 40 candles for pattern detection');
        return;
    }
    
    var patterns = [];
    
    // 1. Double Top Detection
    var dt = detectDoubleTop(data);
    if (dt) patterns.push(dt);
    
    // 2. Double Bottom Detection
    var db = detectDoubleBottom(data);
    if (db) patterns.push(db);
    
    // 3. Head & Shoulders Detection
    var hs = detectHeadAndShoulders(data);
    if (hs) patterns.push(hs);
    
    // 4. Ascending Triangle
    var at = detectAscendingTriangle(data);
    if (at) patterns.push(at);
    
    // 5. Descending Triangle
    var dt2 = detectDescendingTriangle(data);
    if (dt2) patterns.push(dt2);
    
    // 6. Bull Flag
    var bf = detectBullFlag(data);
    if (bf) patterns.push(bf);
    
    // 7. Bear Flag
    var bf2 = detectBearFlag(data);
    if (bf2) patterns.push(bf2);
    
    renderPatterns(patterns);
    
    // Add markers for detected patterns
    addPatternMarkers(patterns, data);
}

function detectDoubleTop(data) {
    // Look for two peaks at similar price level with a valley in between
    var lookback = Math.min(30, Math.floor(data.length / 2));
    var peak1 = null, peak2 = null, valley = null;
    
    for (var i = data.length - lookback; i < data.length - 5; i++) {
        if (data[i].high > data[i-1].high && data[i].high > data[i+1].high &&
            data[i].high > data[i-2].high && data[i].high > data[i+2].high) {
            if (!peak1) {
                peak1 = { index: i, price: data[i].high, time: data[i].time };
            } else if (i > peak1.index + 5) {
                // Check if price is similar (within 1.5%)
                var pctDiff = Math.abs(data[i].high - peak1.price) / peak1.price;
                if (pctDiff < 0.015) {
                    peak2 = { index: i, price: data[i].high, time: data[i].time };
                    break;
                }
            }
        }
    }
    
    if (peak1 && peak2) {
        // Find valley between peaks
        var valleyPrice = Infinity;
        var valleyIdx = peak1.index;
        for (var j = peak1.index; j <= peak2.index; j++) {
            if (data[j].low < valleyPrice) {
                valleyPrice = data[j].low;
                valleyIdx = j;
            }
        }
        
        var neckline = (peak1.price + peak2.price) / 2;
        var target = neckline - (peak1.price - valleyPrice);
        
        return {
            name: 'Double Top',
            direction: 'bearish',
            strength: 'Medium',
            confidence: Math.round((1 - Math.abs(peak1.price - peak2.price) / peak1.price) * 70 + 20),
            targetPrice: target,
            currentPrice: data[data.length - 1].close,
            time: data[data.length - 1].time,
        };
    }
    return null;
}

function detectDoubleBottom(data) {
    var lookback = Math.min(30, Math.floor(data.length / 2));
    var bottom1 = null, bottom2 = null, peak = null;
    
    for (var i = data.length - lookback; i < data.length - 5; i++) {
        if (data[i].low < data[i-1].low && data[i].low < data[i+1].low &&
            data[i].low < data[i-2].low && data[i].low < data[i+2].low) {
            if (!bottom1) {
                bottom1 = { index: i, price: data[i].low, time: data[i].time };
            } else if (i > bottom1.index + 5) {
                var pctDiff = Math.abs(data[i].low - bottom1.price) / bottom1.price;
                if (pctDiff < 0.015) {
                    bottom2 = { index: i, price: data[i].low, time: data[i].time };
                    break;
                }
            }
        }
    }
    
    if (bottom1 && bottom2) {
        var peakPrice = 0;
        var peakIdx = bottom1.index;
        for (var j = bottom1.index; j <= bottom2.index; j++) {
            if (data[j].high > peakPrice) {
                peakPrice = data[j].high;
                peakIdx = j;
            }
        }
        
        var neckline = (bottom1.price + bottom2.price) / 2;
        var target = neckline + (peakPrice - bottom1.price);
        
        return {
            name: 'Double Bottom',
            direction: 'bullish',
            strength: 'Medium',
            confidence: Math.round((1 - Math.abs(bottom1.price - bottom2.price) / bottom1.price) * 70 + 20),
            targetPrice: target,
            currentPrice: data[data.length - 1].close,
            time: data[data.length - 1].time,
        };
    }
    return null;
}

function detectHeadAndShoulders(data) {
    // Simplified H&S: look for 3 peaks with middle being highest
    var peaks = [];
    for (var i = data.length - 50; i < data.length - 5; i++) {
        if (data[i].high > data[i-1].high && data[i].high > data[i+1].high &&
            data[i].high > data[i-2].high && data[i].high > data[i+2].high) {
            peaks.push({ index: i, price: data[i].high, time: data[i].time });
        }
    }
    
    // ============================================================
    // STRATEGY CENTER FUNCTIONS
    // ============================================================
    
    function filterStrategies(category) {
        // Update active filter button
        document.querySelectorAll('.strat-filter-btn').forEach(btn => btn.classList.remove('active'));
        const activeBtn = document.querySelector(`.strat-filter-btn[data-filter="${category}"]`);
        if (activeBtn) activeBtn.classList.add('active');
    
        // Filter strategy cards
        document.querySelectorAll('#strategies-grid .strategy-card').forEach(card => {
            if (category === 'all') {
                card.style.display = '';
            } else {
                const cat = card.getAttribute('data-category');
                card.style.display = cat === category ? '' : 'none';
            }
        });
    }
    
    async function toggleStrategy(name) {
        try {
            const result = await apiPost('/api/v1/strategies/toggle', { name: name });
            if (result && result.success) {
                showNotification(`Strategy "${name}" toggled successfully`);
                loadStrategiesData();
            } else {
                showNotification(`Failed to toggle strategy "${name}"`, 'error');
            }
        } catch(e) {
            console.warn('Toggle strategy unavailable:', e);
            showNotification('Strategy toggle API not available yet', 'warning');
        }
    }
    
    function showStrategyConfig(name) {
        // Show a modal or inline config panel for the strategy
        const configHtml = `
            <div style="position:fixed;top:0;left:0;right:0;bottom:0;background:rgba(0,0,0,0.6);z-index:9999;display:flex;align-items:center;justify-content:center;"
                 onclick="if(event.target===this)this.remove()">
                <div style="background:var(--card-bg);border:1px solid var(--border);border-radius:12px;padding:24px;max-width:480px;width:90%;max-height:80vh;overflow-y:auto;">
                    <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:16px;">
                        <h3 style="margin:0;font-size:16px;font-weight:600;">Configure: ${name.charAt(0).toUpperCase() + name.slice(1)}</h3>
                        <button class="btn btn-sm btn-ghost" onclick="this.closest('[style*=\\'fixed\\']').remove()"><i class="fas fa-times"></i></button>
                    </div>
                    <p style="color:var(--text-muted);font-size:13px;margin-bottom:16px;">Strategy configuration will be available once the backend API is connected.</p>
                    <div style="display:flex;gap:8px;justify-content:flex-end;">
                        <button class="btn btn-sm btn-outline" onclick="this.closest('[style*=\\'fixed\\']').remove()">Close</button>
                    </div>
                </div>
            </div>
        `;
        const temp = document.createElement('div');
        temp.innerHTML = configHtml;
        document.body.appendChild(temp.firstElementChild);
    }
    
    if (peaks.length >= 3) {
        var last3 = peaks.slice(-3);
        var left = last3[0], head = last3[1], right = last3[2];
        
        // Head should be highest
        if (head.price > left.price && head.price > right.price) {
            // Shoulders at similar level
            var shoulderDiff = Math.abs(left.price - right.price) / left.price;
            if (shoulderDiff < 0.03) {
                var neckline = (left.price + right.price) / 2;
                var target = neckline - (head.price - neckline);
                
                return {
                    name: 'Head & Shoulders',
                    direction: 'bearish',
                    strength: 'High',
                    confidence: Math.round((1 - shoulderDiff) * 60 + 30),
                    targetPrice: target,
                    currentPrice: data[data.length - 1].close,
                    time: data[data.length - 1].time,
                };
            }
        }
    }
    return null;
}

function detectAscendingTriangle(data) {
    // Higher lows, flat resistance
    var recent = data.slice(-30);
    var highs = recent.map(function(d) { return d.high; });
    var lows = recent.map(function(d) { return d.low; });
    
    var maxHigh = Math.max.apply(null, highs);
    var minLow = Math.min.apply(null, lows);
    var firstLow = lows[0];
    var lastLow = lows[lows.length - 1];
    
    // Resistance is flat (highs within 1%), lows are rising
    var highRange = (maxHigh - Math.min.apply(null, highs)) / maxHigh;
    var lowRising = (lastLow - firstLow) / firstLow;
    
    if (highRange < 0.01 && lowRising > 0.02) {
        var target = maxHigh + (maxHigh - minLow) * 0.5;
        return {
            name: 'Ascending Triangle',
            direction: 'bullish',
            strength: 'Medium',
            confidence: 65,
            targetPrice: target,
            currentPrice: data[data.length - 1].close,
            time: data[data.length - 1].time,
        };
    }
    return null;
}

function detectDescendingTriangle(data) {
    // Lower highs, flat support
    var recent = data.slice(-30);
    var highs = recent.map(function(d) { return d.high; });
    var lows = recent.map(function(d) { return d.low; });
    
    var maxHigh = Math.max.apply(null, highs);
    var minLow = Math.min.apply(null, lows);
    var firstHigh = highs[0];
    var lastHigh = highs[highs.length - 1];
    
    // Support is flat (lows within 1%), highs are falling
    var lowRange = (maxHigh - minLow) / maxHigh;
    var highFalling = (firstHigh - lastHigh) / firstHigh;
    
    if (lowRange < 0.01 && highFalling > 0.02) {
        var target = minLow - (maxHigh - minLow) * 0.5;
        return {
            name: 'Descending Triangle',
            direction: 'bearish',
            strength: 'Medium',
            confidence: 65,
            targetPrice: target,
            currentPrice: data[data.length - 1].close,
            time: data[data.length - 1].time,
        };
    }
    return null;
}

function detectBullFlag(data) {
    // Sharp upward move (flagpole) followed by consolidation
    var recent = data.slice(-25);
    if (recent.length < 25) return null;
    
    var mid = Math.floor(recent.length / 2);
    var firstHalf = recent.slice(0, mid);
    var secondHalf = recent.slice(mid);
    
    var firstChange = (firstHalf[firstHalf.length - 1].close - firstHalf[0].close) / firstHalf[0].close;
    var secondChange = (secondHalf[secondHalf.length - 1].close - secondHalf[0].close) / secondHalf[0].close;
    
    if (firstChange > 0.05 && Math.abs(secondChange) < 0.02) {
        var target = recent[recent.length - 1].close + (firstHalf[firstHalf.length - 1].close - firstHalf[0].close);
        return {
            name: 'Bull Flag',
            direction: 'bullish',
            strength: 'Medium',
            confidence: 60,
            targetPrice: target,
            currentPrice: data[data.length - 1].close,
            time: data[data.length - 1].time,
        };
    }
    return null;
}

function detectBearFlag(data) {
    // Sharp downward move (flagpole) followed by consolidation
    var recent = data.slice(-25);
    if (recent.length < 25) return null;
    
    var mid = Math.floor(recent.length / 2);
    var firstHalf = recent.slice(0, mid);
    var secondHalf = recent.slice(mid);
    
    var firstChange = (firstHalf[firstHalf.length - 1].close - firstHalf[0].close) / firstHalf[0].close;
    var secondChange = (secondHalf[secondHalf.length - 1].close - secondHalf[0].close) / secondHalf[0].close;
    
    if (firstChange < -0.05 && Math.abs(secondChange) < 0.02) {
        var target = recent[recent.length - 1].close + (firstHalf[firstHalf.length - 1].close - firstHalf[0].close);
        return {
            name: 'Bear Flag',
            direction: 'bearish',
            strength: 'Medium',
            confidence: 60,
            targetPrice: target,
            currentPrice: data[data.length - 1].close,
            time: data[data.length - 1].time,
        };
    }
    return null;
}

function renderPatterns(patterns) {
    var listEl = document.getElementById('pattern-list');
    if (!listEl) return;
    
    if (patterns.length === 0) {
        listEl.innerHTML = '<div class="pattern-empty">No patterns detected</div>';
        return;
    }
    
    listEl.innerHTML = patterns.map(function(p) {
        var icon = p.direction === 'bullish' ? 'fa-arrow-up' : 'fa-arrow-down';
        var dirClass = p.direction === 'bullish' ? 'bullish' : 'bearish';
        var targetStr = p.targetPrice ? '$' + p.targetPrice.toFixed(2) : '--';
        return '<div class="pattern-item">' +
            '<span class="pattern-icon"><i class="fas ' + icon + '" style="color:' + (p.direction === 'bullish' ? 'var(--green)' : 'var(--red)') + '"></i></span>' +
            '<span class="pattern-name">' + p.name + '</span>' +
            '<span class="pattern-direction ' + dirClass + '">' + p.direction.toUpperCase() + '</span>' +
            '<span class="pattern-strength">Target: ' + targetStr + '</span>' +
            '<span class="pattern-strength">Conf: ' + p.confidence + '%</span>' +
            '</div>';
    }).join('');
}

function addPatternMarkers(patterns, data) {
    if (!candleSeries) return;
    
    patternMarkers = patterns.map(function(p) {
        var color = p.direction === 'bullish' ? '#22c55e' : '#ef4444';
        var shape = p.direction === 'bullish' ? 'arrowUp' : 'arrowDown';
        return {
            time: p.time,
            position: p.direction === 'bullish' ? 'belowBar' : 'aboveBar',
            color: color,
            shape: shape,
            text: p.name,
            size: 1,
        };
    });
    
    // Combine with drawing markers
    var allMarkers = drawingMarkers.concat(patternMarkers);
    candleSeries.setMarkers(allMarkers);
}

// ============================================================
// MULTI-TIMEFRAME ANALYSIS
// ============================================================

function loadMultiTimeframe(timeframe) {
    // Update active button
    document.querySelectorAll('.chart-tool-mtf').forEach(function(btn) {
        btn.classList.remove('active');
    });
    var btn = document.querySelector('.chart-tool-mtf[data-mtf="' + timeframe + '"]');
    if (btn) btn.classList.add('active');
    
    // Show MTF panel
    var panel = document.getElementById('mtf-panel');
    if (panel) panel.style.display = 'block';
    
    // Fetch data for multiple timeframes
    var timeframes = ['15m', '1h', '4h', '1d'];
    var grid = document.getElementById('mtf-panel-grid');
    if (!grid) return;
    
    grid.innerHTML = '<div style="grid-column:1/-1;text-align:center;padding:16px;color:var(--text-muted)"><i class="fas fa-spinner fa-spin"></i> Loading...</div>';
    
    Promise.all(timeframes.map(function(tf) {
        var url = getChartDataUrl(currentSymbol, tf, 60);
        return fetch(url).then(function(r) { return r.json(); }).then(function(d) { return d && d.candles ? d.candles : []; }).catch(function() { return []; });
    })).then(function(results) {
        grid.innerHTML = '';
        results.forEach(function(data, idx) {
            var tf = timeframes[idx];
            if (!data || data.length === 0) {
                grid.innerHTML += '<div class="mtf-card"><div class="mtf-timeframe">' + tf + '</div><div style="color:var(--text-muted);font-size:12px;">No data</div></div>';
                return;
            }
            
            var last = data[data.length - 1];
            var open = last.open;
            var close = last.close;
            var change = ((close - open) / open) * 100;
            var trend = change > 1 ? 'bullish' : (change < -1 ? 'bearish' : 'neutral');
            
            grid.innerHTML += '<div class="mtf-card" onclick="switchChartIntervalTo(\'' + tf + '\')">' +
                '<div class="mtf-timeframe">' + tf + '</div>' +
                '<div class="mtf-price">$' + close.toFixed(2) + '</div>' +
                '<div class="mtf-change ' + (change >= 0 ? 'up' : 'down') + '">' + (change >= 0 ? '+' : '') + change.toFixed(2) + '%</div>' +
                '<div class="mtf-trend ' + trend + '">' + trend + '</div>' +
                '</div>';
        });
    });
}

function switchChartIntervalTo(interval) {
    var sel = document.getElementById('chart-interval');
    if (sel) {
        sel.value = interval;
        switchChartInterval();
    }
}

// ============================================================
// REPLAY MODE
// ============================================================

let replayMode = false;
let replayData = [];
let replayIndex = 0;
let replayInterval = null;
let replayPlaying = false;

function toggleReplayMode() {
    replayMode = !replayMode;
    var btn = document.getElementById('btn-replay');
    var playBtn = document.getElementById('btn-replay-play');
    var prevBtn = document.getElementById('btn-replay-prev');
    var nextBtn = document.getElementById('btn-replay-next');
    var counter = document.getElementById('replay-counter');
    
    if (replayMode) {
        // Enter replay mode - snapshot current data
        if (!candleSeries) return;
        replayData = candleSeries.data().slice();
        replayIndex = replayData.length;
        
        if (btn) btn.classList.add('active');
        if (playBtn) playBtn.disabled = false;
        if (prevBtn) prevBtn.disabled = false;
        if (nextBtn) nextBtn.disabled = false;
        if (counter) {
            counter.style.display = 'inline';
            counter.textContent = replayIndex + '/' + replayData.length;
        }
        
        // Disconnect live WS
        if (binanceWs) {
            binanceWs.close();
            binanceWs = null;
        }
        
        showNotification('Replay mode activated — ' + replayData.length + ' candles loaded');
    } else {
        // Exit replay mode
        if (btn) btn.classList.remove('active');
        if (playBtn) playBtn.disabled = true;
        if (prevBtn) prevBtn.disabled = true;
        if (nextBtn) nextBtn.disabled = true;
        if (counter) counter.style.display = 'none';
        
        stopReplayPlay();
        
        // Restore full data
        if (candleSeries) {
            candleSeries.setData(replayData);
        }
        
        // Reconnect live WS
        connectBinanceWebSocket();
        
        replayData = [];
        replayIndex = 0;
    }
}

function toggleReplayPlay() {
    if (replayPlaying) {
        stopReplayPlay();
    } else {
        startReplayPlay();
    }
}

function startReplayPlay() {
    if (replayIndex >= replayData.length) {
        replayIndex = 0;
    }
    
    replayPlaying = true;
    var btn = document.getElementById('btn-replay-play');
    if (btn) btn.innerHTML = '<i class="fas fa-pause"></i>';
    
    replayInterval = setInterval(function() {
        if (replayIndex < replayData.length) {
            replayIndex++;
            updateReplayDisplay();
        } else {
            stopReplayPlay();
        }
    }, 500); // 2 candles per second
}

function stopReplayPlay() {
    replayPlaying = false;
    if (replayInterval) {
        clearInterval(replayInterval);
        replayInterval = null;
    }
    var btn = document.getElementById('btn-replay-play');
    if (btn) btn.innerHTML = '<i class="fas fa-play"></i>';
}

function replayStep(direction) {
    var newIndex = replayIndex + direction;
    if (newIndex >= 0 && newIndex <= replayData.length) {
        replayIndex = newIndex;
        updateReplayDisplay();
    }
}

function updateReplayDisplay() {
    if (!candleSeries) return;
    
    var displayData = replayData.slice(0, replayIndex);
    candleSeries.setData(displayData);
    
    var counter = document.getElementById('replay-counter');
    if (counter) counter.textContent = replayIndex + '/' + replayData.length;
    
    // Update info panel with last candle
    if (displayData.length > 0) {
        updateInfoPanel(displayData[displayData.length - 1]);
        updatePriceDisplay(displayData[displayData.length - 1].close, displayData[0].close);
    }
}

// ============================================================
// STRATEGY OVERLAY
// ============================================================

let strategyOverlaySeries = null;

function loadStrategyOverlay(strategyId) {
    // Remove existing overlay
    if (strategyOverlaySeries) {
        try { chart.removeSeries(strategyOverlaySeries); } catch(e) {}
        strategyOverlaySeries = null;
    }
    
    if (!strategyId || !candleSeries) return;
    
    var data = candleSeries.data();
    if (data.length === 0) return;
    
    // Generate simulated strategy signals based on strategy type
    var signals = generateStrategySignals(strategyId, data);
    
    // Add markers for entry/exit points
    var markers = signals.map(function(s) {
        return {
            time: s.time,
            position: s.type === 'entry' ? 'belowBar' : 'aboveBar',
            color: s.type === 'entry' ? '#22c55e' : '#ef4444',
            shape: s.type === 'entry' ? 'arrowUp' : 'arrowDown',
            text: s.type === 'entry' ? 'BUY' : 'SELL',
            size: 1,
        };
    });
    
    // Combine with existing markers
    var existingMarkers = drawingMarkers.concat(patternMarkers);
    candleSeries.setMarkers(existingMarkers.concat(markers));
    
    // Add equity curve line
    if (signals.length > 0) {
        var equityData = [];
        var balance = 10000;
        var position = 0;
        var entryPrice = 0;
        
        data.forEach(function(candle) {
            var signal = signals.find(function(s) { return s.time === candle.time; });
            if (signal && signal.type === 'entry') {
                position = 1;
                entryPrice = candle.close;
            } else if (signal && signal.type === 'exit' && position > 0) {
                var pnl = (candle.close - entryPrice) / entryPrice * balance;
                balance += pnl;
                position = 0;
            }
            equityData.push({ time: candle.time, value: balance });
        });
        
        strategyOverlaySeries = chart.addLineSeries({
            color: 'rgba(139,92,246,0.6)',
            lineWidth: 1,
            lineStyle: 2,
            priceLineVisible: false,
            lastValueVisible: false,
            crosshairMarkerVisible: false,
        });
        strategyOverlaySeries.setData(equityData);
    }
    
    showNotification('Strategy overlay: ' + strategyId + ' (' + signals.length + ' signals)');
}

function generateStrategySignals(strategyId, data) {
    var signals = [];
    var lookback = 20;
    
    if (data.length < lookback + 10) return signals;
    
    if (strategyId === 'momentum') {
        // Momentum: buy when price > SMA(20) by 2%, sell when price < SMA(20)
        var sma20 = [];
        for (var i = 0; i < data.length; i++) {
            if (i >= lookback - 1) {
                var sum = 0;
                for (var j = i - lookback + 1; j <= i; j++) sum += data[j].close;
                sma20.push({ time: data[i].time, value: sum / lookback });
            }
        }
        
        for (var k = lookback; k < data.length; k++) {
            var sma = sma20[k - lookback + 1] ? sma20[k - lookback + 1].value : 0;
            var pctAbove = (data[k].close - sma) / sma;
            
            if (pctAbove > 0.02 && signals.length % 2 === 0) {
                signals.push({ time: data[k].time, type: 'entry' });
            } else if (pctAbove < 0 && signals.length % 2 === 1) {
                signals.push({ time: data[k].time, type: 'exit' });
            }
        }
    } else if (strategyId === 'basis_carry') {
        // Basis Carry: simplified - buy on dips, sell on pumps
        for (var m = lookback; m < data.length; m++) {
            var range = data[m].high - data[m].low;
            var body = Math.abs(data[m].close - data[m].open);
            var isDoji = body < range * 0.1;
            
            if (isDoji && signals.length % 2 === 0) {
                signals.push({ time: data[m].time, type: 'entry' });
            } else if (m > 0 && data[m].close > data[m-1].high * 1.02 && signals.length % 2 === 1) {
                signals.push({ time: data[m].time, type: 'exit' });
            }
        }
    } else if (strategyId === 'gamma_scalping') {
        // Gamma Scalping: buy when volatility is high (large ranges)
        for (var n = lookback; n < data.length; n++) {
            var atr = 0;
            for (var p = n - 14; p <= n; p++) {
                if (p > 0) atr += data[p].high - data[p].low;
            }
            atr /= 14;
            
            var currentRange = data[n].high - data[n].low;
            if (currentRange > atr * 1.5 && signals.length % 2 === 0) {
                signals.push({ time: data[n].time, type: 'entry' });
            } else if (currentRange < atr * 0.5 && signals.length % 2 === 1) {
                signals.push({ time: data[n].time, type: 'exit' });
            }
        }
    } else if (strategyId === 'grid') {
        // Grid Trading: periodic entries and exits
        for (var q = lookback; q < data.length; q += 10) {
            if (signals.length % 2 === 0) {
                signals.push({ time: data[q].time, type: 'entry' });
            } else {
                signals.push({ time: data[q].time, type: 'exit' });
            }
        }
    } else if (strategyId === 'mean_reversion') {
        // Mean Reversion: buy when RSI < 30 (oversold), sell when RSI > 70 (overbought)
        for (var r = lookback; r < data.length; r++) {
            var gains = 0, losses = 0;
            for (var s = r - 14; s < r; s++) {
                var diff = data[s].close - data[s-1].close;
                if (diff > 0) gains += diff; else losses -= diff;
            }
            var avgGain = gains / 14, avgLoss = losses / 14;
            var rs = avgLoss === 0 ? 100 : avgGain / avgLoss;
            var rsi = 100 - (100 / (1 + rs));
            
            if (rsi < 30 && signals.length % 2 === 0) {
                signals.push({ time: data[r].time, type: 'entry' });
            } else if (rsi > 70 && signals.length % 2 === 1) {
                signals.push({ time: data[r].time, type: 'exit' });
            }
        }
    } else if (strategyId === 'liquidation') {
        // Liquidation: buy on sharp drops (>3% in one candle), sell on recovery
        for (var t = lookback; t < data.length; t++) {
            if (t > 0) {
                var drop = (data[t].close - data[t-1].close) / data[t-1].close;
                if (drop < -0.03 && signals.length % 2 === 0) {
                    signals.push({ time: data[t].time, type: 'entry' });
                } else if (drop > 0.02 && signals.length % 2 === 1) {
                    signals.push({ time: data[t].time, type: 'exit' });
                }
            }
        }
    } else if (strategyId === 'cash') {
        // Cash: no signals (capital preservation strategy)
        // This strategy intentionally generates no trading signals
    } else if (strategyId === 'arbitrage') {
        // Arbitrage: simplified spread-based signals
        // Buy when price is near recent low, sell near recent high
        for (var u = lookback; u < data.length; u++) {
            var low20 = data[u].close;
            var high20 = data[u].close;
            for (var v = u - 20; v <= u; v++) {
                if (data[v].low < low20) low20 = data[v].low;
                if (data[v].high > high20) high20 = data[v].high;
            }
            var range = high20 - low20;
            var positionInRange = range === 0 ? 0.5 : (data[u].close - low20) / range;
            
            if (positionInRange < 0.2 && signals.length % 2 === 0) {
                signals.push({ time: data[u].time, type: 'entry' });
            } else if (positionInRange > 0.8 && signals.length % 2 === 1) {
                signals.push({ time: data[u].time, type: 'exit' });
            }
        }
    } else if (strategyId === 'scalping') {
        // Scalping: quick entries on small pullbacks in uptrend
        for (var w = lookback; w < data.length; w++) {
            if (w > 5) {
                var shortMa = (data[w].close + data[w-1].close + data[w-2].close) / 3;
                var longMa = (data[w].close + data[w-1].close + data[w-2].close + data[w-3].close + data[w-4].close) / 5;
                var dip = (data[w].low - data[w-1].close) / data[w-1].close;
                
                if (shortMa > longMa && dip < -0.005 && signals.length % 2 === 0) {
                    signals.push({ time: data[w].time, type: 'entry' });
                } else if (dip > 0.01 && signals.length % 2 === 1) {
                    signals.push({ time: data[w].time, type: 'exit' });
                }
            }
        }
    } else if (strategyId === 'swing') {
        // Swing: medium-term trend following with MACD-style logic
        for (var x = lookback; x < data.length; x++) {
            var fastSum = 0, slowSum = 0;
            for (var y = x - 12; y <= x; y++) fastSum += data[y].close;
            for (var z = x - 26; z <= x; z++) slowSum += data[z].close;
            var fastEma = fastSum / 12;
            var slowEma = slowSum / 26;
            var macd = fastEma - slowEma;
            
            // Previous MACD
            var prevFastSum = 0, prevSlowSum = 0;
            for (var a = x - 13; a <= x - 1; a++) prevFastSum += data[a].close;
            for (var b = x - 27; b <= x - 1; b++) prevSlowSum += data[b].close;
            var prevMacd = (prevFastSum / 12) - (prevSlowSum / 26);
            
            if (macd > 0 && prevMacd <= 0 && signals.length % 2 === 0) {
                signals.push({ time: data[x].time, type: 'entry' });
            } else if (macd < 0 && prevMacd >= 0 && signals.length % 2 === 1) {
                signals.push({ time: data[x].time, type: 'exit' });
            }
        }
    }
    
    return signals;
}

function toggleIndicator(indicator) {
    const checked = document.getElementById('indicator-' + indicator).checked;
    
    if (indicator === 'sma') {
        if (checked) {
            // Calculate and add SMA (20-period)
            const data = candleSeries.data();
            if (data.length < 20) return;
            const smaData = [];
            for (let i = 19; i < data.length; i++) {
                let sum = 0;
                for (let j = i - 19; j <= i; j++) {
                    sum += data[j].close;
                }
                smaData.push({ time: data[i].time, value: sum / 20 });
            }
            smaLine = chart.addLineSeries({
                color: '#f59e0b',
                lineWidth: 1,
                priceLineVisible: false,
                lastValueVisible: false,
            });
            smaLine.setData(smaData);
        } else {
            if (smaLine) {
                chart.removeSeries(smaLine);
                smaLine = null;
            }
        }
    }
    
    if (indicator === 'ema') {
        if (checked) {
            const data = candleSeries.data();
            if (data.length < 20) return;
            const emaData = [];
            const multiplier = 2 / (21);
            let ema = data.slice(0, 20).reduce((s, d) => s + d.close, 0) / 20;
            for (let i = 0; i < data.length; i++) {
                if (i >= 20) {
                    ema = (data[i].close - ema) * multiplier + ema;
                }
                emaData.push({ time: data[i].time, value: ema });
            }
            emaLine = chart.addLineSeries({
                color: '#8b5cf6',
                lineWidth: 1,
                priceLineVisible: false,
                lastValueVisible: false,
            });
            emaLine.setData(emaData);
        } else {
            if (emaLine) {
                chart.removeSeries(emaLine);
                emaLine = null;
            }
        }
    }
    
    if (indicator === 'bollinger') {
        if (checked) {
            const data = candleSeries.data();
            if (data.length < 20) return;
            const period = 20;
            const bbData = [];
            for (let i = period - 1; i < data.length; i++) {
                const slice = data.slice(i - period + 1, i + 1);
                const mean = slice.reduce((s, d) => s + d.close, 0) / period;
                const variance = slice.reduce((s, d) => s + Math.pow(d.close - mean, 2), 0) / period;
                const std = Math.sqrt(variance);
                bbData.push({
                    time: data[i].time,
                    top: mean + 2 * std,
                    middle: mean,
                    bottom: mean - 2 * std,
                });
            }
            
            bollingerTop = chart.addLineSeries({
                color: 'rgba(59,130,246,0.4)',
                lineWidth: 1,
                priceLineVisible: false,
                lastValueVisible: false,
            });
            bollingerMiddle = chart.addLineSeries({
                color: 'rgba(59,130,246,0.6)',
                lineWidth: 1,
                priceLineVisible: false,
                lastValueVisible: false,
            });
            bollingerBottom = chart.addLineSeries({
                color: 'rgba(59,130,246,0.4)',
                lineWidth: 1,
                priceLineVisible: false,
                lastValueVisible: false,
            });
            
            bollingerTop.setData(bbData.map(d => ({ time: d.time, value: d.top })));
            bollingerMiddle.setData(bbData.map(d => ({ time: d.time, value: d.middle })));
            bollingerBottom.setData(bbData.map(d => ({ time: d.time, value: d.bottom })));
        } else {
            [bollingerTop, bollingerMiddle, bollingerBottom].forEach(s => {
                if (s) { chart.removeSeries(s); }
            });
            bollingerTop = bollingerMiddle = bollingerBottom = null;
        }
    }
}

// ============================================================
// Chart Export — Save chart as PNG image
// ============================================================
function exportChart() {
    if (!chart) {
        showNotification('No chart to export', 'warning');
        return;
    }
    try {
        const dataUrl = chart.takeScreenshot();
        const link = document.createElement('a');
        link.download = 'chart_' + (currentChartSymbol || 'symbol') + '_' + Date.now() + '.png';
        link.href = dataUrl;
        document.body.appendChild(link);
        link.click();
        document.body.removeChild(link);
        showNotification('Chart exported as PNG', 'success');
    } catch (e) {
        console.error('Chart export error:', e);
        showNotification('Failed to export chart', 'error');
    }
}

// ============================================================
// Show Orders on Chart — Overlay order markers on candlestick chart
// ============================================================
async function showOrdersOnChart() {
    if (!chart || !candleSeries) {
        showNotification('Chart not initialized', 'warning');
        return;
    }
    try {
        const data = await apiGet('/api/v1/orders/history?limit=50');
        if (data && data.orders && data.orders.length > 0) {
            const markers = data.orders
                .filter(function(o) { return o.time && o.price; })
                .map(function(o) {
                    var ts = typeof o.time === 'number' ? o.time : new Date(o.time).getTime() / 1000;
                    return {
                        time: ts,
                        position: o.side === 'buy' ? 'belowBar' : 'aboveBar',
                        color: o.side === 'buy' ? '#26a69a' : '#ef5350',
                        shape: o.side === 'buy' ? 'arrowUp' : 'arrowDown',
                        text: (o.side === 'buy' ? 'B ' : 'S ') + (o.quantity || o.qty || '')
                    };
                });
            if (markers.length > 0) {
                candleSeries.setMarkers(markers);
                showNotification(markers.length + ' orders shown on chart', 'success');
            } else {
                showNotification('No orders with price data to display', 'info');
            }
        } else {
            showNotification('No order history available', 'info');
        }
    } catch (e) {
        console.error('Failed to load orders for chart:', e);
        showNotification('Failed to load order markers', 'error');
    }
}

// ============================================================
// Clear Chart Markers
// ============================================================
function clearChartMarkers() {
    if (candleSeries) {
        candleSeries.setMarkers([]);
        showNotification('Chart markers cleared', 'info');
    }
}

// Handle resize
window.addEventListener('resize', () => {
    if (chart) {
        const container = document.getElementById('tv-chart');
        if (container) {
            chart.applyOptions({ width: container.clientWidth });
        }
    }
});
// ============================================================
// Prediction Panel — Load & Render Predictions & Accuracy
// ============================================================

let predictionPollInterval = null;

async function loadPredictions() {
    try {
        const [predRes, accRes] = await Promise.all([
            fetch('/api/v1/predictions'),
            fetch('/api/v1/predictions/accuracy')
        ]);
        if (!predRes.ok || !accRes.ok) return;
        const predData = await predRes.json();
        const accData = await accRes.json();
        renderPredictions(predData, accData);
    } catch (err) {
        // Silently ignore — prediction panel is optional
    }
}

function renderPredictions(predData, accData) {
    // --- Phase 1: Ensemble Prediction ---
    const ensembleData = predData.ensemble || {};
    const calibrationData = predData.calibration || {};
    const learningData = predData.continuous_learning || {};

    // Ensemble badge (action)
    const badgeEl = document.getElementById('ensemble-badge');
    if (badgeEl && ensembleData.action) {
        const action = ensembleData.action.toLowerCase();
        badgeEl.textContent = ensembleData.action;
        badgeEl.className = 'ensemble-badge ' + action;
    } else if (badgeEl) {
        badgeEl.textContent = '--';
        badgeEl.className = 'ensemble-badge';
    }

    // Ensemble metrics
    const setEnsembleVal = (id, value, suffix = '', decimals = 1) => {
        const el = document.getElementById(id);
        if (!el) return;
        const numVal = typeof value === 'number' ? value : 0;
        el.textContent = numVal.toFixed(decimals) + suffix;
        el.className = 'ensemble-value';
        // Color coding
        if (id === 'ensemble-prob-up' || id === 'ensemble-confidence' || id === 'ensemble-consensus') {
            if (numVal >= 0.7) el.classList.add('good');
            else if (numVal >= 0.4) el.classList.add('warn');
            else el.classList.add('bad');
        } else if (id === 'ensemble-risk') {
            const risk = (ensembleData.risk || '').toLowerCase();
            if (risk === 'low') el.classList.add('good');
            else if (risk === 'medium') el.classList.add('warn');
            else el.classList.add('bad');
        } else if (id === 'ensemble-liquidity') {
            if (numVal >= 0.7) el.classList.add('good');
            else if (numVal >= 0.4) el.classList.add('warn');
            else el.classList.add('bad');
        }
    };

    setEnsembleVal('ensemble-prob-up', ensembleData.probability_up, '%', 1);
    setEnsembleVal('ensemble-confidence', ensembleData.confidence, '%', 1);
    setEnsembleVal('ensemble-consensus', ensembleData.consensus_strength, '%', 1);
    setEnsembleVal('ensemble-risk', ensembleData.risk || '--');
    setEnsembleVal('ensemble-return', ensembleData.expected_return, '%', 2);
    setEnsembleVal('ensemble-volatility', ensembleData.volatility, '%', 2);
    setEnsembleVal('ensemble-drawdown', ensembleData.expected_drawdown, '%', 2);
    setEnsembleVal('ensemble-liquidity', ensembleData.liquidity_score, '', 2);
    setEnsembleVal('ensemble-slippage', ensembleData.slippage_estimate, ' bps', 1);
    setEnsembleVal('ensemble-models', ensembleData.n_models, '', 0);

    // Calibration status
    const calSection = document.getElementById('ensemble-calibration');
    if (calSection && calibrationData.n_samples > 0) {
        calSection.style.display = 'flex';
        const methodEl = document.getElementById('calibration-method');
        if (methodEl) methodEl.textContent = calibrationData.calibration_method || 'none';
        const brierEl = document.getElementById('calibration-brier');
        if (brierEl) brierEl.textContent = 'Brier: ' + (calibrationData.average_brier_score || 0).toFixed(4);
        const eceEl = document.getElementById('calibration-ece');
        if (eceEl) eceEl.textContent = 'ECE: ' + (calibrationData.ece || 0).toFixed(4);
    } else if (calSection) {
        calSection.style.display = 'none';
    }

    // Continuous learning
    const learnSection = document.getElementById('ensemble-learning');
    if (learnSection && learningData.total_trades > 0) {
        learnSection.style.display = 'block';
        const tradesEl = document.getElementById('learning-trades');
        if (tradesEl) tradesEl.textContent = (learningData.total_trades || 0) + ' trades';
        const driftEl = document.getElementById('learning-drift');
        if (driftEl) driftEl.textContent = (learningData.drift_alerts || 0) + ' drift alerts';
        const retrainEl = document.getElementById('learning-retrain');
        if (retrainEl) retrainEl.textContent = (learningData.retrain_triggers || 0) + ' retrain triggers';

        // Leaderboard
        const lbContainer = document.getElementById('learning-leaderboard');
        if (lbContainer && learningData.leaderboard && learningData.leaderboard.length > 0) {
            lbContainer.innerHTML = '';
            learningData.leaderboard.forEach(entry => {
                const item = document.createElement('div');
                item.className = 'leaderboard-item';
                item.innerHTML = `
                    <span class="leaderboard-rank">#${entry.rank}</span>
                    <span class="leaderboard-name">${entry.model_name}</span>
                    <span class="leaderboard-score">${entry.composite_score}</span>
                    <span class="leaderboard-accuracy">${entry.accuracy}%</span>
                    <span class="leaderboard-trades">${entry.n_trades} trades</span>
                `;
                lbContainer.appendChild(item);
            });
        } else if (lbContainer) {
            lbContainer.innerHTML = '<div style="font-size:10px;color:var(--text-secondary);padding:4px;">No leaderboard data yet.</div>';
        }
    } else if (learnSection) {
        learnSection.style.display = 'none';
    }

    // --- Signals ---
    const signalsContainer = document.getElementById('prediction-signals');
    if (signalsContainer && predData.strategies && predData.strategies.length > 0) {
        signalsContainer.innerHTML = '';
        predData.strategies.forEach(s => {
            const direction = s.direction || 0;
            const action = direction > 0 ? 'BUY' : (direction < 0 ? 'SELL' : 'HOLD');
            const confidence = s.confidence || 0;
            const weight = s.weight || 0;
            const badge = document.createElement('span');
            badge.className = `signal-badge signal-${action.toLowerCase()}`;
            badge.innerHTML = `${s.name}: <strong>${action}</strong> <small>(${(confidence * 100).toFixed(0)}% conf, ${(weight * 100).toFixed(0)}% alloc)</small>`;
            signalsContainer.appendChild(badge);
        });
    } else if (signalsContainer) {
        signalsContainer.innerHTML = '<span class="signal-badge signal-hold">No active strategies</span>';
    }

    // --- Symbol-level signals ---
    const aggContainer = document.getElementById('prediction-aggregate');
    if (aggContainer && predData.signals && predData.signals.length > 0) {
        aggContainer.innerHTML = '';
        predData.signals.forEach(sig => {
            const chip = document.createElement('span');
            chip.className = `signal-badge signal-${sig.action.toLowerCase()} signal-lg`;
            chip.innerHTML = `${sig.symbol}: <strong>${sig.action}</strong> (${(sig.confidence * 100).toFixed(0)}%)`;
            aggContainer.appendChild(chip);
        });
    }

    // --- Accuracy Cards ---
    if (accData) {
        const setCard = (id, value, suffix = '', decimals = 1) => {
            const el = document.getElementById(id);
            if (!el) return;
            const numVal = typeof value === 'number' ? value : 0;
            el.textContent = numVal.toFixed(decimals) + suffix;
            el.className = 'accuracy-value';
            if (numVal >= 70) el.classList.add('good');
            else if (numVal >= 40) el.classList.add('warn');
            else el.classList.add('bad');
        };
        setCard('acc-overall', accData.overall, '%');
        setCard('acc-meta', accData.meta_confidence, '%');
        setCard('acc-winrate', accData.win_rate, '%');
        setCard('acc-strategies', accData.total_predictions, '', 0);
    }

    // --- Drift Analysis ---
    const driftContainer = document.getElementById('prediction-drift');
    if (driftContainer && predData.drift) {
        driftContainer.innerHTML = '';
        const driftData = predData.drift;
        const drifts = driftData.details
            ? Object.entries(driftData.details).map(([k, v]) => ({ strategy: k, ...v }))
            : [];

        drifts.forEach(d => {
            const item = document.createElement('div');
            item.className = 'drift-item';
            const z = d.z_score || 0;
            const action = d.action || 'monitor';
            item.innerHTML = `
                <span class="drift-strategy">${d.strategy || 'Unknown'}</span>
                <span class="drift-zscore">z=${z.toFixed(2)}</span>
                <span class="drift-action drift-${action}">${action.toUpperCase()}</span>
            `;
            driftContainer.appendChild(item);
        });
    } else if (driftContainer) {
        driftContainer.innerHTML = '<div class="drift-item"><span class="drift-strategy">No drift data</span></div>';
    }
}

function startPredictionPolling() {
    stopPredictionPolling();
    loadPredictions();
    predictionPollInterval = setInterval(loadPredictions, 30000);
}

function stopPredictionPolling() {
    if (predictionPollInterval) {
        clearInterval(predictionPollInterval);
        predictionPollInterval = null;
    }
}

// ============================================================
// MULTI-USER SAAS — Registration, Profile, Exchanges, Wallet, Admin
// ============================================================

// --- Login Form Switching ---
function showRegisterForm() {
    document.getElementById('login-form-container').classList.add('hidden');
    document.getElementById('apikey-login-container').classList.add('hidden');
    document.getElementById('register-container').classList.remove('hidden');
}

function showLogin() {
    document.getElementById('login-overlay').classList.remove('hidden');
    document.getElementById('login-form-container').classList.remove('hidden');
    document.getElementById('apikey-login-container').classList.add('hidden');
    document.getElementById('register-container').classList.add('hidden');
    document.getElementById('2fa-login-container').classList.add('hidden');
}

function showApiLoginForm() {
    document.getElementById('login-form-container').classList.add('hidden');
    document.getElementById('apikey-login-container').classList.remove('hidden');
    document.getElementById('register-container').classList.add('hidden');
}

// --- Registration ---
async function handleRegister(event) {
    event.preventDefault();
    const fullName = document.getElementById('reg-name').value;
    const email = document.getElementById('reg-email').value;
    const company = document.getElementById('reg-company').value;
    const password = document.getElementById('reg-password').value;
    const confirm = document.getElementById('reg-confirm').value;
    const btn = document.getElementById('register-btn');
    const errorEl = document.getElementById('register-error');

    // Client-side validation
    if (password !== confirm) {
        errorEl.querySelector('span').textContent = 'Passwords do not match';
        errorEl.classList.remove('hidden');
        return;
    }

    if (password.length < 8) {
        errorEl.querySelector('span').textContent = 'Password must be at least 8 characters';
        errorEl.classList.remove('hidden');
        return;
    }

    btn.querySelector('.btn-text').classList.add('hidden');
    btn.querySelector('.btn-loader').classList.remove('hidden');
    btn.disabled = true;
    errorEl.classList.add('hidden');

    try {
        const response = await fetch('/api/v1/auth/register', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                full_name: fullName,
                email: email,
                company: company || undefined,
                password: password
            })
        });

        if (!response.ok) {
            const data = await response.json();
            throw new Error(data.detail || 'Registration failed');
        }

        const data = await response.json();

        // Show success with credentials
        document.getElementById('register-form').classList.add('hidden');
        document.getElementById('register-success').classList.remove('hidden');
        document.getElementById('reg-result-userid').textContent = data.user_id;
        document.getElementById('reg-result-apikey').textContent = data.api_key;
        document.getElementById('reg-result-apisecret').textContent = data.api_secret;
        document.getElementById('register-credentials').classList.remove('hidden');

        // Auto-fill email login form
        document.getElementById('login-email').value = email;
        document.getElementById('login-password').value = password;

    } catch (err) {
        errorEl.querySelector('span').textContent = err.message;
        errorEl.classList.remove('hidden');
    } finally {
        btn.querySelector('.btn-text').classList.remove('hidden');
        btn.querySelector('.btn-loader').classList.add('hidden');
        btn.disabled = false;
    }
}

// --- API Key Login (Alternative) ---
async function handleApiKeyLogin(event) {
    event.preventDefault();
    const apiKey = document.getElementById('api-key').value;
    const apiSecret = document.getElementById('api-secret').value;
    const btn = document.getElementById('apikey-login-btn');
    const errorEl = document.getElementById('apikey-login-error');

    btn.querySelector('.btn-text').classList.add('hidden');
    btn.querySelector('.btn-loader').classList.remove('hidden');
    btn.disabled = true;
    errorEl.classList.add('hidden');

    try {
        const response = await fetch('/api/v1/auth/login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ api_key: apiKey, api_secret: apiSecret })
        });

        if (!response.ok) {
            const data = await response.json();
            throw new Error(data.detail || 'Login failed');
        }

        const data = await response.json();
        accessToken = data.access_token;
        localStorage.setItem('quantbot_token', accessToken);
        hideLogin();
        showDashboard();
        connectWebSocket();
    } catch (err) {
        errorEl.querySelector('span').textContent = err.message;
        errorEl.classList.remove('hidden');
    } finally {
        btn.querySelector('.btn-text').classList.remove('hidden');
        btn.querySelector('.btn-loader').classList.add('hidden');
        btn.disabled = false;
    }
}

// --- Profile ---
async function loadProfile() {
    try {
        const profile = await apiGet('/api/v1/auth/profile');
        // Update user menu
        const avatarEl = document.getElementById('user-avatar');
        const nameEl = document.getElementById('user-name');
        const planEl = document.getElementById('user-plan');

        if (avatarEl) {
            const initials = (profile.full_name || profile.email || 'U').charAt(0).toUpperCase();
            avatarEl.textContent = initials;
        }
        if (nameEl) nameEl.textContent = profile.full_name || profile.email || 'User';
        if (planEl) planEl.textContent = (profile.plan || 'free').charAt(0).toUpperCase() + (profile.plan || 'free').slice(1);

        // Fill profile form
        document.getElementById('prof-name').value = profile.full_name || '';
        document.getElementById('prof-email').value = profile.email || '';
        document.getElementById('prof-company').value = profile.company || '';
        if (document.getElementById('prof-timezone')) {
            document.getElementById('prof-timezone').value = profile.settings?.timezone || 'UTC';
        }

        // Fill settings (legacy settings form)
        if (profile.settings) {
            const themeEl = document.getElementById('set-theme');
            if (themeEl) themeEl.value = profile.settings.theme || 'dark';
        }

        // Load 2FA status
        load2FAStatus();
    } catch (e) {
        console.error('Failed to load profile:', e);
    }
}

async function handleUpdateProfile(event) {
    event.preventDefault();
    const btn = event.target.querySelector('button[type="submit"]');
    const originalText = btn.innerHTML;
    btn.innerHTML = '<span class="btn-loader" style="display:inline-block"></span>';
    btn.disabled = true;

    try {
        const response = await fetch('/api/v1/auth/profile', {
            method: 'PUT',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${accessToken}`
            },
            body: JSON.stringify({
                full_name: document.getElementById('prof-name').value,
                company: document.getElementById('prof-company').value || undefined
            })
        });
        if (!response.ok) throw new Error('Failed to update');
        showNotification('Profile updated successfully');
        loadProfile();
    } catch (e) {
        showNotification('Failed to update profile');
    } finally {
        btn.innerHTML = originalText;
        btn.disabled = false;
    }
}

async function handleChangePassword(event) {
    event.preventDefault();
    const currentPw = document.getElementById('pw-current').value;
    const newPw = document.getElementById('pw-new').value;
    const confirmPw = document.getElementById('pw-confirm').value;

    if (newPw !== confirmPw) {
        showNotification('New passwords do not match');
        return;
    }
    if (newPw.length < 8) {
        showNotification('Password must be at least 8 characters');
        return;
    }

    const btn = event.target.querySelector('button[type="submit"]');
    const originalText = btn.innerHTML;
    btn.innerHTML = '<span class="btn-loader" style="display:inline-block"></span>';
    btn.disabled = true;

    try {
        const response = await fetch('/api/v1/auth/change-password', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${accessToken}`
            },
            body: JSON.stringify({
                current_password: currentPw,
                new_password: newPw
            })
        });
        if (!response.ok) {
            const data = await response.json();
            throw new Error(data.detail || 'Failed to change password');
        }
        showNotification('Password changed successfully');
        document.getElementById('pw-current').value = '';
        document.getElementById('pw-new').value = '';
        document.getElementById('pw-confirm').value = '';
    } catch (e) {
        showNotification(e.message || 'Failed to change password');
    } finally {
        btn.innerHTML = originalText;
        btn.disabled = false;
    }
}

async function handleUpdateSettings(event) {
    event.preventDefault();
    const btn = event.target.querySelector('button[type="submit"]');
    const originalText = btn.innerHTML;
    btn.innerHTML = '<span class="btn-loader" style="display:inline-block"></span>';
    btn.disabled = true;

    try {
        const response = await fetch('/api/v1/auth/settings', {
            method: 'PUT',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${accessToken}`
            },
            body: JSON.stringify({
                notifications: document.getElementById('notif-email-trade')?.checked || false,
                theme: document.getElementById('set-theme')?.value || 'dark',
                timezone: document.getElementById('prof-timezone')?.value || 'UTC'
            })
        });
        if (!response.ok) throw new Error('Failed to update settings');
        showNotification('Settings updated successfully');
    } catch (e) {
        showNotification('Failed to update settings');
    } finally {
        btn.innerHTML = originalText;
        btn.disabled = false;
    }
}

// --- Exchange Connections ---
async function loadExchangeConnections() {
    // Update exchange card status badges
    try {
        const exchanges = await apiGet('/api/v1/auth/exchanges');
        const connectedMap = {};
        if (exchanges && exchanges.length > 0) {
            exchanges.forEach(function(ex) {
                connectedMap[ex.exchange] = ex;
            });
        }

        // Update card statuses
        ['binance', 'coinbase', 'okx'].forEach(function(name) {
            var statusEl = document.getElementById('ex-' + name + '-status');
            if (statusEl) {
                var conn = connectedMap[name];
                if (conn) {
                    statusEl.textContent = 'Connected';
                    statusEl.style.color = 'var(--accent)';
                } else {
                    statusEl.textContent = 'Not Connected';
                    statusEl.style.color = '';
                }
            }
        });

        // Populate exchanges-tbody table
        var tbody = document.getElementById('exchanges-tbody');
        if (tbody) {
            if (exchanges && exchanges.length > 0) {
                tbody.innerHTML = exchanges.map(function(ex) {
                    return '<tr>' +
                        '<td>' + (ex.exchange || '—') + '</td>' +
                        '<td style="font-family:monospace;font-size:12px;">' + (ex.label || '—') + '</td>' +
                        '<td><span style="color:' + (ex.is_active !== false ? 'var(--accent)' : 'var(--red)') + '">' + (ex.is_active !== false ? 'Connected' : 'Inactive') + '</span></td>' +
                        '<td>' + (ex.balance != null ? '$' + Number(ex.balance).toLocaleString(undefined, {minimumFractionDigits:2}) : '—') + '</td>' +
                        '<td><button class="btn btn-sm btn-outline" onclick="handleRemoveExchange(\'' + ex.id + '\')"><i class="fas fa-trash"></i> Remove</button></td>' +
                        '</tr>';
                }).join('');
            } else {
                tbody.innerHTML = '<tr><td colspan="5" class="table-empty">No exchanges connected</td></tr>';
            }
        }

        // Also populate exchanges-list for the card-style view
        var listEl = document.getElementById('exchanges-list');
        if (listEl) {
            if (exchanges && exchanges.length > 0) {
                listEl.innerHTML = exchanges.map(function(ex) {
                    return '<div class="exchange-item" style="display:flex;justify-content:space-between;align-items:center;padding:10px 12px;background:var(--card-bg);border:1px solid var(--border);border-radius:6px;margin-bottom:6px;">' +
                        '<div style="display:flex;align-items:center;gap:10px;">' +
                        '<i class="fas fa-exchange-alt" style="color:var(--accent);"></i>' +
                        '<div><div style="font-weight:600;font-size:14px;">' + (ex.exchange || 'Exchange') + '</div>' +
                        '<div style="font-size:12px;color:var(--text-secondary);">' + (ex.label || '') + (ex.balance ? ' · Balance: $' + Number(ex.balance).toLocaleString() : '') + '</div></div></div>' +
                        '<div style="display:flex;align-items:center;gap:8px;">' +
                        '<span style="font-size:12px;color:' + (ex.is_active !== false ? 'var(--accent)' : 'var(--red)') + '">' + (ex.is_active !== false ? 'Connected' : 'Inactive') + '</span>' +
                        '<button class="btn-icon" onclick="handleRemoveExchange(\'' + ex.id + '\')" title="Remove"><i class="fas fa-trash"></i></button></div></div>';
                }).join('');
            } else {
                listEl.innerHTML = '<div style="text-align:center;padding:20px;color:var(--text-secondary);"><i class="fas fa-plug" style="font-size:24px;margin-bottom:8px;display:block;"></i><p>No exchange connections yet. Add one above.</p></div>';
            }
        }
    } catch (e) {
        console.error('Failed to load exchanges:', e);
        var listEl2 = document.getElementById('exchanges-list');
        if (listEl2) listEl2.innerHTML = '<div style="text-align:center;padding:20px;color:var(--red);"><i class="fas fa-exclamation-triangle"></i><p>Failed to load exchanges.</p></div>';
    }
}

function connectExchange(name) {
    // Scroll to the exchange form and pre-select the exchange
    var form = document.getElementById('exchange-form');
    if (form) {
        var select = document.getElementById('exchange-name');
        if (select) select.value = name;
        form.scrollIntoView({ behavior: 'smooth', block: 'center' });
    }
}

async function handleAddExchange(event) {
    event.preventDefault();
    const exchange = document.getElementById('exchange-name').value;
    const label = document.getElementById('exchange-label').value;
    const apiKey = document.getElementById('exchange-api-key').value;
    const apiSecret = document.getElementById('exchange-api-secret').value;
    const btn = event.target.querySelector('button[type="submit"]');
    const originalText = btn.innerHTML;
    btn.innerHTML = '<span class="btn-loader" style="display:inline-block"></span>';
    btn.disabled = true;

    try {
        const response = await fetch('/api/v1/auth/exchanges', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${accessToken}`
            },
            body: JSON.stringify({
                exchange,
                label: label || undefined,
                api_key: apiKey,
                api_secret: apiSecret
            })
        });
        if (!response.ok) {
            const data = await response.json();
            throw new Error(data.detail || 'Failed to add exchange');
        }
        showNotification('Exchange connected successfully');
        document.getElementById('exchange-form').reset();
        loadExchangeConnections();
    } catch (e) {
        showNotification(e.message || 'Failed to add exchange');
    } finally {
        btn.innerHTML = originalText;
        btn.disabled = false;
    }
}

async function handleRemoveExchange(connectionId) {
    if (!confirm('Remove this exchange connection?')) return;

    try {
        const response = await fetch(`/api/v1/auth/exchanges/${connectionId}`, {
            method: 'DELETE',
            headers: { 'Authorization': `Bearer ${accessToken}` }
        });
        if (!response.ok) throw new Error('Failed to remove');
        showNotification('Exchange connection removed');
        loadExchangeConnections();
    } catch (e) {
        showNotification('Failed to remove exchange');
    }
}

// --- Wallet ---
async function loadWallet() {
    try {
        const wallet = await apiGet('/api/v1/auth/wallet');
        const balance = Number(wallet.balance || 0);
        const totalDeposits = Number(wallet.total_deposits || 0);
        const totalWithdrawals = Number(wallet.total_withdrawals || 0);
        const totalExchangeBalance = Number(wallet.total_exchange_balance || 0);
        const totalBalance = balance + totalExchangeBalance;

        document.getElementById('wallet-balance').textContent = '$' + totalBalance.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
        document.getElementById('wallet-available').textContent = '$' + balance.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
        document.getElementById('wallet-in-orders').textContent = '$' + (totalExchangeBalance > 0 ? totalExchangeBalance.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2}) : '0.00');
        document.getElementById('wallet-currency').textContent = 'USD';

        // Show exchange balances in the exchange balances container
        const exchangeContainer = document.getElementById('wallet-exchange-balances');
        if (exchangeContainer) {
            if (wallet.exchange_balances && wallet.exchange_balances.length > 0) {
                let html = '<h4 style="margin:16px 0 8px;color:var(--text-secondary);font-size:13px;text-transform:uppercase;letter-spacing:0.5px;">Connected Exchange Balances</h4>';
                html += '<div style="display:flex;flex-direction:column;gap:8px;">';
                wallet.exchange_balances.forEach(eb => {
                    html += '<div style="display:flex;justify-content:space-between;align-items:center;padding:8px 12px;background:var(--bg-card);border-radius:8px;">';
                    html += '<div><strong>' + eb.label + '</strong><br><span style="font-size:12px;color:var(--text-secondary);">' + eb.exchange + '</span></div>';
                    html += '<div style="font-weight:600;color:var(--accent-green);">$' + Number(eb.balance || 0).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2}) + '</div>';
                    html += '</div>';
                });
                html += '</div>';
                if (totalExchangeBalance > 0) {
                    html += '<div style="display:flex;justify-content:space-between;padding:10px 12px;margin-top:8px;border-top:1px solid var(--border-color);font-weight:600;">';
                    html += '<span>Total Exchange Balance</span>';
                    html += '<span style="color:var(--accent-green);">$' + totalExchangeBalance.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2}) + '</span>';
                    html += '</div>';
                }
                exchangeContainer.innerHTML = html;
            } else {
                exchangeContainer.innerHTML = '<div style="margin-top:16px;padding:16px;text-align:center;color:var(--text-secondary);font-size:13px;">No exchange connections yet. <a href="#" onclick="switchTab(\'exchanges\');return false;" style="color:var(--accent);">Connect an exchange</a> to see your real trading balance.</div>';
            }
        }
    } catch (e) {
        console.error('Failed to load wallet:', e);
    }
}

async function handleDeposit(event) {
    event.preventDefault();
    const amount = parseFloat(document.getElementById('deposit-amount').value);
    if (!amount || amount <= 0) {
        showNotification('Please enter a valid amount');
        return;
    }

    const btn = event.target.querySelector('button[type="submit"]');
    const originalText = btn.innerHTML;
    btn.innerHTML = '<span class="btn-loader" style="display:inline-block"></span>';
    btn.disabled = true;

    try {
        const response = await fetch('/api/v1/auth/wallet/deposit', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${accessToken}`
            },
            body: JSON.stringify({ amount })
        });
        if (!response.ok) {
            const data = await response.json();
            throw new Error(data.detail || 'Deposit failed');
        }
        showNotification('$' + amount.toFixed(2) + ' deposited successfully');
        document.getElementById('deposit-amount').value = '';
        loadWallet();
    } catch (e) {
        showNotification(e.message || 'Deposit failed');
    } finally {
        btn.innerHTML = originalText;
        btn.disabled = false;
    }
}

async function handleWithdraw(event) {
    event.preventDefault();
    const amount = parseFloat(document.getElementById('withdraw-amount').value);
    if (!amount || amount <= 0) {
        showNotification('Please enter a valid amount');
        return;
    }

    const btn = event.target.querySelector('button[type="submit"]');
    const originalText = btn.innerHTML;
    btn.innerHTML = '<span class="btn-loader" style="display:inline-block"></span>';
    btn.disabled = true;

    try {
        const response = await fetch('/api/v1/auth/wallet/withdraw', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${accessToken}`
            },
            body: JSON.stringify({ amount })
        });
        if (!response.ok) {
            const data = await response.json();
            throw new Error(data.detail || 'Withdrawal failed');
        }
        showNotification('$' + amount.toFixed(2) + ' withdrawn successfully');
        document.getElementById('withdraw-amount').value = '';
        loadWallet();
    } catch (e) {
        showNotification(e.message || 'Withdrawal failed');
    } finally {
        btn.innerHTML = originalText;
        btn.disabled = false;
    }
}

// --- Markets Data ---
async function loadMarketsData() {
    try {
        const tickerData = [];
        // Fetch tickers from backend proxy to avoid CORS issues
        try {
            const tickers = await apiGet('/api/v1/markets/tickers');
            if (tickers && Array.isArray(tickers)) {
                for (const data of tickers) {
                    const sym = data.symbol;
                    const shortSym = sym.replace('USDT', '').toLowerCase();
                    const priceEl = document.getElementById('mkt-' + shortSym + '-price');
                    const changeEl = document.getElementById('mkt-' + shortSym + '-change');
                    const volEl = document.getElementById('mkt-' + shortSym + '-vol');
                    if (priceEl) priceEl.textContent = '$' + parseFloat(data.lastPrice).toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
                    if (changeEl) {
                        const pct = parseFloat(data.priceChangePercent);
                        changeEl.textContent = (pct >= 0 ? '+' : '') + pct.toFixed(2) + '%';
                        changeEl.style.color = pct >= 0 ? 'var(--accent)' : 'var(--red)';
                    }
                    if (volEl) volEl.textContent = '$' + (parseFloat(data.quoteVolume) / 1e6).toFixed(1) + 'M';
                    tickerData.push({
                        symbol: sym.replace('USDT', ''),
                        price: parseFloat(data.lastPrice),
                        change: parseFloat(data.priceChangePercent),
                        volume: parseFloat(data.quoteVolume)
                    });
                }
            }
        } catch(e) { console.error('Failed to load tickers from backend:', e); }

        // Sort for gainers/losers/volume leaders
        const sortedByChange = [...tickerData].sort(function(a, b) { return b.change - a.change; });
        const gainers = sortedByChange.filter(function(t) { return t.change > 0; }).slice(0, 5);
        const losers = sortedByChange.filter(function(t) { return t.change < 0; }).reverse().slice(0, 5);
        const byVolume = [...tickerData].sort(function(a, b) { return b.volume - a.volume; }).slice(0, 5);

        function renderList(containerId, items, showChange) {
            const container = document.getElementById(containerId);
            if (!container) return;
            if (items.length === 0) {
                container.innerHTML = '<div class="ma-empty">No data available</div>';
                return;
            }
            container.innerHTML = items.map(function(t) {
                var changeStr = (t.change >= 0 ? '+' : '') + t.change.toFixed(2) + '%';
                var changeClass = t.change >= 0 ? 'up' : 'down';
                var priceStr = '$' + t.price.toLocaleString(undefined, {minimumFractionDigits: 2, maximumFractionDigits: 2});
                return '<div class="ma-item">' +
                    '<span class="ma-symbol">' + t.symbol + '/USDT</span>' +
                    '<span class="ma-price">' + priceStr + '</span>' +
                    (showChange ? '<span class="ma-change ' + changeClass + '">' + changeStr + '</span>' : '') +
                    '</div>';
            }).join('');
        }

        renderList('mkt-gainers', gainers, true);
        renderList('mkt-losers', losers, true);
        renderList('mkt-volume-leaders', byVolume, false);

        // Render market heatmap
        renderMarketHeatmap(tickerData);
    } catch(e) { console.error('Markets load error:', e); }

    // Load market overview from API
    try {
        const overview = await apiGet('/api/v1/markets/overview');
        if (overview) {
            setText('mkt-total-cap', overview.total_market_cap ? '$' + (overview.total_market_cap / 1e12).toFixed(2) + 'T' : '--');
            setText('mkt-global-volume', overview.total_volume ? '$' + (overview.total_volume / 1e9).toFixed(2) + 'B' : '--');
            setText('mkt-btc-dom', overview.btc_dominance != null ? overview.btc_dominance.toFixed(1) + '%' : '--');
            setText('mkt-eth-dom', overview.eth_dominance != null ? overview.eth_dominance.toFixed(1) + '%' : '--');
            setText('mkt-fear-greed', overview.fear_greed_index != null ? overview.fear_greed_index : '--');
            setText('mkt-total-oi', overview.total_open_interest ? '$' + (overview.total_open_interest / 1e9).toFixed(2) + 'B' : '--');
        }
    } catch(e) {}

    // Load funding rates
    try {
        const funding = await apiGet('/api/v1/markets/funding');
        if (funding && funding.rates) {
            var container = document.getElementById('mkt-funding-rates');
            if (container) {
                container.innerHTML = funding.rates.slice(0, 5).map(function(r) {
                    var rateStr = (r.rate * 100).toFixed(4) + '%';
                    var cls = r.rate > 0 ? 'up' : 'down';
                    return '<div class="ma-item"><span class="ma-symbol">' + r.symbol + '</span><span class="ma-change ' + cls + '">' + rateStr + '</span></div>';
                }).join('');
            }
        }
    } catch(e) {}

    // Load open interest
    try {
        const oi = await apiGet('/api/v1/markets/open-interest');
        if (oi && oi.assets) {
            var container = document.getElementById('mkt-open-interest');
            if (container) {
                container.innerHTML = oi.assets.slice(0, 5).map(function(a) {
                    return '<div class="ma-item"><span class="ma-symbol">' + a.symbol + '</span><span class="ma-price">$' + (a.oi / 1e9).toFixed(2) + 'B</span></div>';
                }).join('');
            }
        }
    } catch(e) {}

    // Load liquidations
    try {
        const liq = await apiGet('/api/v1/markets/liquidations');
        if (liq && liq.total) {
            var container = document.getElementById('mkt-liquidations');
            if (container) {
                var totalLiq = liq.total;
                var longs = liq.longs || 0;
                var shorts = liq.shorts || 0;
                container.innerHTML =
                    '<div class="ma-item"><span class="ma-symbol">Total 24h</span><span class="ma-change down">$' + (totalLiq / 1e6).toFixed(2) + 'M</span></div>' +
                    '<div class="ma-item"><span class="ma-symbol">Longs</span><span class="ma-change down">$' + (longs / 1e6).toFixed(2) + 'M</span></div>' +
                    '<div class="ma-item"><span class="ma-symbol">Shorts</span><span class="ma-change up">$' + (shorts / 1e6).toFixed(2) + 'M</span></div>' +
                    '<div class="ma-item"><span class="ma-symbol">Long/Short Ratio</span><span class="ma-price">' + (liq.long_short_ratio || '--') + '</span></div>';
            }
        }
    } catch(e) {}

    // Load market breadth
    try {
        const breadth = await apiGet('/api/v1/markets/breadth');
        if (breadth) {
            setText('mkt-advancers', breadth.advancers || '--');
            setText('mkt-decliners', breadth.decliners || '--');
            setText('mkt-unchanged', breadth.unchanged || '--');
            setText('mkt-high52w', breadth.high_52w || '--');
            setText('mkt-low52w', breadth.low_52w || '--');
            setText('mkt-ad-ratio', breadth.ad_ratio != null ? breadth.ad_ratio.toFixed(2) : '--');
        }
    } catch(e) {}
}

function renderMarketHeatmap(tickerData) {
    var container = document.getElementById('market-heatmap');
    if (!container) return;
    if (!tickerData || tickerData.length === 0) {
        container.innerHTML = '<div class="heatmap-loading">No data available</div>';
        return;
    }
    // Determine min/max change for color scaling
    var changes = tickerData.map(function(t) { return t.change; });
    var maxAbs = Math.max(Math.abs(Math.min.apply(null, changes)), Math.abs(Math.max.apply(null, changes)));
    if (maxAbs === 0) maxAbs = 1;
    container.innerHTML = tickerData.map(function(t) {
        var intensity = Math.abs(t.change) / maxAbs;
        var isPositive = t.change >= 0;
        var r, g, b;
        if (isPositive) {
            // Green gradient: light to dark green
            r = Math.round(34 + (1 - intensity) * 40);
            g = Math.round(180 - intensity * 80);
            b = Math.round(34 + (1 - intensity) * 40);
        } else {
            // Red gradient: light to dark red
            r = Math.round(220 + intensity * 35);
            g = Math.round(80 - intensity * 60);
            b = Math.round(80 - intensity * 60);
        }
        var bgColor = 'rgb(' + r + ',' + g + ',' + b + ')';
        var changeStr = (t.change >= 0 ? '+' : '') + t.change.toFixed(2) + '%';
        return '<div class="heatmap-cell" style="background:' + bgColor + ';" title="' + t.symbol + '/USDT: ' + changeStr + '">' +
            '<div class="heatmap-symbol">' + t.symbol + '</div>' +
            '<div class="heatmap-price">$' + t.price.toLocaleString(undefined, {minimumFractionDigits:2, maximumFractionDigits:2}) + '</div>' +
            '<div class="heatmap-change">' + changeStr + '</div>' +
            '</div>';
    }).join('');
}

function setText(id, value) {
    var el = document.getElementById(id);
    if (el) el.textContent = value;
}

async function loadSentimentData() {
    try {
        const data = await apiGet('/api/v1/sentiment/summary');
        
        // Update summary stats
        setText('sent-overall', data.overall_label ? data.overall_label.replace('_', ' ').replace(/\b\w/g, c => c.toUpperCase()) : '--');
        setText('sent-mentions', data.total_mentions_24h != null ? data.total_mentions_24h.toLocaleString() : '--');
        setText('sent-positive', data.positive_pct != null ? data.positive_pct + '%' : '--');
        setText('sent-negative', data.negative_pct != null ? data.negative_pct + '%' : '--');
        
        // Update Fear & Greed gauge
        if (data.fear_greed_index != null) {
            const idx = data.fear_greed_index;
            const gauge = document.getElementById('fear-greed-gauge');
            if (gauge) {
                const gaugeValue = gauge.querySelector('.gauge-value');
                if (gaugeValue) gaugeValue.style.width = idx + '%';
            }
            const label = document.getElementById('fear-greed-label');
            if (label) {
                const labelText = idx < 25 ? 'Extreme Fear' : idx < 45 ? 'Fear' : idx < 55 ? 'Neutral' : idx < 75 ? 'Greed' : 'Extreme Greed';
                label.textContent = labelText + ` (${idx})`;
            }
        }
        
        // Update source sentiment
        if (data.sources) {
            if (data.sources.reddit) setText('reddit-sentiment', data.sources.reddit.score != null ? data.sources.reddit.score.toFixed(2) : '--');
            if (data.sources.news) setText('source-news-sentiment', data.sources.news.score != null ? data.sources.news.score.toFixed(2) : '--');
            if (data.sources.twitter) setText('twitter-sentiment', data.sources.twitter.score != null ? data.sources.twitter.score.toFixed(2) : '--');
        }
        
        // Update asset table
        const tbody = document.getElementById('sentiment-tbody');
        if (tbody && data.assets && data.assets.length > 0) {
            tbody.innerHTML = '';
            data.assets.forEach(function(asset) {
                const tr = document.createElement('tr');
                const sentimentClass = asset.label === 'bullish' || asset.label === 'very_bullish' ? 'text-success' :
                                      asset.label === 'bearish' || asset.label === 'very_bearish' ? 'text-danger' : 'text-warning';
                const trendIcon = asset.trend === 'bullish' ? '▲' : asset.trend === 'bearish' ? '▼' : '◆';
                const trendClass = asset.trend === 'bullish' ? 'text-success' : asset.trend === 'bearish' ? 'text-danger' : 'text-muted';
                tr.innerHTML = '<td><strong>' + asset.symbol + '</strong></td>' +
                    '<td class="' + sentimentClass + '">' + (asset.label ? asset.label.replace('_', ' ') : 'neutral') + '</td>' +
                    '<td>' + (asset.sentiment_score != null ? asset.sentiment_score.toFixed(4) : '--') + '</td>' +
                    '<td>' + (asset.mentions_24h != null ? asset.mentions_24h.toLocaleString() : '--') + '</td>' +
                    '<td>' + (asset.positive_pct != null ? asset.positive_pct + '%' : '--') + '</td>' +
                    '<td>' + (asset.negative_pct != null ? asset.negative_pct + '%' : '--') + '</td>' +
                    '<td class="' + trendClass + '">' + trendIcon + ' ' + (asset.trend ? asset.trend.charAt(0).toUpperCase() + asset.trend.slice(1) : '--') + '</td>';
                tbody.appendChild(tr);
            });
        } else if (tbody) {
            tbody.innerHTML = '<tr><td colspan="7" class="table-empty">No sentiment data available</td></tr>';
        }
    } catch(e) { console.error('Sentiment load error:', e); }
}

async function loadOnchainData() {
    try {
        const data = await apiGet('/api/v1/onchain/summary');
        // Populate hero stats (HTML IDs: oc-btc-hash, oc-eth-gas, oc-active-addr, oc-exchange-flow)
        if (data.btc_hash_rate) document.getElementById('oc-btc-hash').textContent = data.btc_hash_rate + ' EH/s';
        if (data.gas_fees) document.getElementById('oc-eth-gas').textContent = data.gas_fees + ' Gwei';
        if (data.active_addresses) document.getElementById('oc-active-addr').textContent = Number(data.active_addresses).toLocaleString();
        if (data.exchange_flow) document.getElementById('oc-exchange-flow').textContent = data.exchange_flow.charAt(0).toUpperCase() + data.exchange_flow.slice(1);

        // Populate on-chain metrics table (HTML ID: onchain-tbody)
        const tbody = document.getElementById('onchain-tbody');
        if (tbody && data.metrics && data.metrics.length > 0) {
            tbody.innerHTML = data.metrics.map(m => {
                const signalClass = m.signal === 'bullish' ? 'signal-bullish' : m.signal === 'bearish' ? 'signal-bearish' : 'signal-neutral';
                return `<tr>
                    <td>${m.metric || '-'}</td>
                    <td>${m.value || '-'}</td>
                    <td>${m.change_24h || '-'}</td>
                    <td>${m.change_7d || '-'}</td>
                    <td class="${signalClass}">${m.signal ? m.signal.charAt(0).toUpperCase() + m.signal.slice(1) : '-'}</td>
                </tr>`;
            }).join('');
        } else if (tbody) {
            tbody.innerHTML = '<tr><td colspan="5" class="table-empty">No on-chain data available</td></tr>';
        }
    } catch(e) { console.error('Onchain load error:', e); }
}

async function loadWatchlistsData() {
    try {
        const data = await apiGet('/api/v1/watchlist');
        const tbody = document.getElementById('watchlists-tbody');
        if (tbody) {
            if (data && data.length > 0) {
                tbody.innerHTML = data.map(item => `
                    <tr>
                        <td><strong>${item.name || item.symbol || 'Unnamed'}</strong></td>
                        <td>${(item.symbols || item.symbol || '—').split(',').map(s => `<span class="badge badge-sm">${s.trim()}</span>`).join(' ')}</td>
                        <td>${item.created_at ? new Date(item.created_at).toLocaleDateString() : '—'}</td>
                        <td>
                            <button class="btn btn-sm btn-outline" onclick="alert('View watchlist: ${item.name || item.symbol}')" title="View"><i class="fas fa-eye"></i></button>
                            <button class="btn btn-sm btn-outline" onclick="alert('Remove watchlist')" title="Remove" style="margin-left:4px;"><i class="fas fa-trash"></i></button>
                        </td>
                    </tr>
                `).join('');
            } else {
                tbody.innerHTML = '<tr><td colspan="4" class="table-empty">No watchlists yet</td></tr>';
            }
        }
    } catch(e) { console.error('Watchlist load error:', e); }
}

function showCreateWatchlist() {
    const name = prompt('Enter watchlist name:');
    if (name && name.trim()) {
        apiPost('/api/v1/watchlist', { name: name.trim(), symbols: [] })
            .then(() => {
                showNotification('Watchlist "' + name.trim() + '" created');
                loadWatchlistsData();
            })
            .catch(e => showNotification('Failed to create watchlist: ' + e.message));
    }
}

async function loadApiKeys() {
    try {
        const data = await apiGet('/api/v1/auth/api-keys');
        const tbody = document.getElementById('api-keys-tbody');
        if (tbody) {
            if (data && data.length > 0) {
                tbody.innerHTML = data.map(function(key) {
                    return '<tr>' +
                        '<td>' + (key.name || 'API Key') + '</td>' +
                        '<td style="font-family:monospace;font-size:12px">' + (key.key_preview || '****') + '</td>' +
                        '<td>' + ((key.permissions || []).join(', ') || 'Read') + '</td>' +
                        '<td>' + (key.created_at ? new Date(key.created_at).toLocaleDateString() : '--') + '</td>' +
                        '<td>' + (key.last_used ? new Date(key.last_used).toLocaleDateString() : 'Never') + '</td>' +
                        '<td><span style="color:' + (key.is_active !== false ? 'var(--accent)' : 'var(--red)') + '">' + (key.is_active !== false ? 'Active' : 'Inactive') + '</span></td>' +
                        '<td><button class="btn btn-sm btn-outline" onclick="alert(\'Revoke key: ' + (key.name || key.id) + '\')">Revoke</button></td>' +
                        '</tr>';
                }).join('');
            } else {
                tbody.innerHTML = '<tr><td colspan="7" class="table-empty">No API keys yet. Create one above.</td></tr>';
            }
        }

        // Populate summary stats
        var activeCount = data ? data.filter(function(k) { return k.is_active !== false; }).length : 0;
        var totalCount = data ? data.length : 0;
        document.getElementById('api-active-keys').textContent = activeCount + ' / ' + totalCount;
        document.getElementById('api-rate-limit').textContent = '1000/hr';
        document.getElementById('api-requests-today').textContent = data ? data.reduce(function(sum, k) { return sum + (k.requests_today || 0); }, 0) : 0;
        document.getElementById('api-last-used').textContent = data && data.length > 0 ? (data[0].last_used ? new Date(data[0].last_used).toLocaleDateString() : 'Never') : '—';
    } catch(e) { console.error('API keys load error:', e); }
}

function showCreateApiKey() {
    var name = prompt('Enter a name for the new API key:');
    if (name && name.trim()) {
        apiPost('/api/v1/auth/api-keys', { name: name.trim() })
            .then(function(result) {
                if (result && result.api_key) {
                    alert('API Key created!\n\nKey: ' + result.api_key + '\nSecret: ' + (result.api_secret || '') + '\n\nSave these credentials - they won\'t be shown again.');
                    loadApiKeys();
                } else {
                    alert('API key created successfully');
                    loadApiKeys();
                }
            })
            .catch(function(e) {
                alert('Failed to create API key: ' + (e.message || 'Unknown error'));
            });
    }
}

async function loadNotifications() {
    try {
        const data = await apiGet('/api/v1/notifications');
        const container = document.getElementById('notif-list');
        if (container) {
            if (data && data.length > 0) {
                container.innerHTML = data.map(n => `
                    <div class="notification-item" style="padding:12px 16px;border-bottom:1px solid var(--border);display:flex;align-items:center;gap:12px;">
                        <i class="fas ${n.icon || 'fa-bell'}" style="color:${n.color || 'var(--text-muted)'};width:20px;"></i>
                        <div style="flex:1;"><p style="margin:0;font-size:13px;">${n.message}</p><small style="color:var(--text-muted);font-size:11px;">${n.created_at ? new Date(n.created_at).toLocaleString() : ''}</small></div>
                    </div>
                `).join('');
            } else {
                container.innerHTML = '<p style="color:var(--text-muted);text-align:center;padding:40px;">No notifications</p>';
            }
        }
    } catch(e) { console.error('Notifications load error:', e); }
}

function markAllNotifRead() {
    try {
        apiPost('/api/v1/notifications/read-all', {}).then(() => {
            showNotification('All notifications marked as read', 'success');
            loadNotifications();
        }).catch(() => {
            // Fallback: just update UI
            document.querySelectorAll('#notif-list .notification-item').forEach(el => {
                el.style.opacity = '0.5';
            });
            showNotification('All notifications marked as read', 'success');
        });
    } catch(e) {
        showNotification('Failed to mark notifications as read', 'error');
    }
}

async function loadStrategiesData() {
    console.log('>>> loadStrategiesData() START');
    try {
        console.log('>>> Fetching strategies/status...');
        const data = await apiGet('/api/v1/strategies/status');
        console.log('>>> Strategies status received:', data);
        if (data) {
            console.log('>>> Strategy names:', Object.keys(data));
            for (const [name, info] of Object.entries(data)) {
                // Status badge
                const statusEl = document.getElementById(`strat-${name}-status`);
                if (!statusEl) console.warn('>>> DOM element #strat-' + name + '-status NOT FOUND');
                if (statusEl) {
                    statusEl.textContent = info.active ? 'Active' : 'Inactive';
                    statusEl.className = 'strategy-status ' + (info.active ? 'active' : 'inactive');
                }
                // P&L
                const pnlEl = document.getElementById(`strat-${name}-pnl`);
                if (pnlEl) {
                    const pnl = info.pnl != null ? info.pnl : info.unrealized_pnl;
                    pnlEl.textContent = pnl != null ? '$' + pnl.toFixed(2) : '--';
                    pnlEl.style.color = pnl != null ? (pnl >= 0 ? 'var(--green)' : 'var(--red)') : '';
                }
                // Win Rate
                const wrEl = document.getElementById(`strat-${name}-wr`);
                if (wrEl) wrEl.textContent = info.win_rate != null ? (info.win_rate * 100).toFixed(1) + '%' : '--';
                // Signals
                const sigEl = document.getElementById(`strat-${name}-signals`);
                if (sigEl) sigEl.textContent = info.signals != null ? info.signals : (info.trades || 0);
                // Extra stats (Sharpe, Max DD, Avg Hold)
                const sharpeEl = document.getElementById(`strat-${name}-sharpe`);
                if (sharpeEl) sharpeEl.textContent = info.sharpe != null ? info.sharpe.toFixed(2) : '--';
                const maxddEl = document.getElementById(`strat-${name}-maxdd`);
                if (maxddEl) maxddEl.textContent = info.max_dd != null ? (info.max_dd * 100).toFixed(1) + '%' : '--';
                const holdEl = document.getElementById(`strat-${name}-hold`);
                if (holdEl) holdEl.textContent = info.avg_hold != null ? info.avg_hold + 'h' : '--';
                // Show extra stats if any data available
                const extraEl = document.getElementById(`strat-${name}-extra`);
                if (extraEl && (info.sharpe != null || info.max_dd != null || info.avg_hold != null)) {
                    extraEl.style.display = 'flex';
                }
            }
        }
    } catch(e) { console.error('>>> Strategies load error:', e); }

    // Build strategy comparison table
    try {
        const data = await apiGet('/api/v1/strategies/status');
        const tbody = document.getElementById('strategy-comparison-body');
        if (tbody && data) {
            const rows = Object.entries(data).map(([name, info]) => {
                const status = info.active ? 'Active' : 'Inactive';
                const statusClass = info.active ? 'active' : 'inactive';
                const pnl = info.pnl != null ? info.pnl : info.unrealized_pnl;
                const pnlStr = pnl != null ? '$' + pnl.toFixed(2) : '--';
                const pnlColor = pnl != null ? (pnl >= 0 ? 'var(--green)' : 'var(--red)') : '';
                const wr = info.win_rate != null ? (info.win_rate * 100).toFixed(1) + '%' : '--';
                const sharpe = info.sharpe != null ? info.sharpe.toFixed(2) : '--';
                const maxdd = info.max_dd != null ? (info.max_dd * 100).toFixed(1) + '%' : '--';
                const signals = info.signals != null ? info.signals : (info.trades || 0);
                const hold = info.avg_hold != null ? info.avg_hold + 'h' : '--';
                return `<tr>
                    <td><strong>${name.charAt(0).toUpperCase() + name.slice(1)}</strong></td>
                    <td><span class="strategy-status ${statusClass}">${status}</span></td>
                    <td style="color:${pnlColor};font-weight:600;">${pnlStr}</td>
                    <td>${wr}</td>
                    <td>${sharpe}</td>
                    <td>${maxdd}</td>
                    <td>${signals}</td>
                    <td>${hold}</td>
                </tr>`;
            }).join('');
            tbody.innerHTML = rows || '<tr><td colspan="8" style="text-align:center;color:var(--text-muted);">No strategy data available</td></tr>';
        }
    } catch(e) { console.warn('Strategy comparison unavailable:', e); }

    // Load execution algorithms
    try {
        const algos = await apiGet('/api/v1/engine/execution/algorithms');
        if (algos && algos.algorithms && algos.algorithms.length > 0) {
            const grid = document.getElementById('execution-algos-grid');
            if (grid) {
                grid.innerHTML = algos.algorithms.map(a => `
                    <div class="strategy-card">
                        <div class="strategy-card-header">
                            <span class="strategy-name">${a.name || a.type || 'Unknown'}</span>
                            <span class="strategy-status ${a.available ? 'active' : 'inactive'}">${a.available ? 'Available' : 'Unavailable'}</span>
                        </div>
                        <p>${a.description || 'No description'}</p>
                        <div class="strategy-stats">
                            ${a.params ? Object.entries(a.params).map(([k, v]) => `<div class="strategy-stat"><span class="stat-label">${k}</span><span class="stat-value">${typeof v === 'object' ? JSON.stringify(v) : v}</span></div>`).join('') : ''}
                        </div>
                        <div class="strategy-actions">
                            <button class="btn btn-sm btn-outline" onclick="simulateExecution('${a.type || a.name}')">Simulate</button>
                        </div>
                    </div>
                `).join('');
            }
        }
    } catch(e) { console.warn('Execution algorithms unavailable:', e); }

    // Load Kelly sizing recommendation
    try {
        const kelly = await apiGet('/api/v1/engine/kelly');
        if (kelly) {
            const fmt = (v) => v != null ? (v * 100).toFixed(2) + '%' : '--';
            const setKelly = (id, val) => {
                const el = document.getElementById(id);
                if (el) el.textContent = val;
            };
            setKelly('kelly-optimal', fmt(kelly.optimal_fraction));
            setKelly('kelly-growth', fmt(kelly.expected_growth));
            setKelly('kelly-edge', fmt(kelly.edge));
            setKelly('kelly-win-prob', fmt(kelly.win_prob));
            setKelly('kelly-wl-ratio', kelly.win_loss_ratio != null ? kelly.win_loss_ratio.toFixed(2) : '--');
            setKelly('kelly-fractional', fmt(kelly.fractional_kelly));
        }
    } catch(e) { console.warn('Kelly sizing unavailable:', e); }
}

async function loadModelPerformance() {
    try {
        const [accData, predData] = await Promise.all([
            apiGet('/api/v1/predictions/accuracy'),
            apiGet('/api/v1/predictions')
        ]);

        // --- Summary Stats ---
        if (accData && accData.models) {
            const models = Array.isArray(accData.models) ? accData.models : Object.values(accData.models);
            const activeModels = models.filter(m => m.status !== 'inactive');
            document.getElementById('mperf-active').textContent = activeModels.length;

            const avgAcc = models.reduce((s, m) => s + (m.accuracy || 0), 0) / (models.length || 1);
            document.getElementById('mperf-avg-acc').textContent = (avgAcc * 100).toFixed(1) + '%';

            const drifted = models.filter(m => m.drift_score > 0.05);
            document.getElementById('mperf-drift').textContent = drifted.length > 0 ? `${drifted.length} drifted` : 'Normal';
            document.getElementById('mperf-drift').style.color = drifted.length > 0 ? 'var(--red)' : 'var(--accent)';

            const needsRetrain = models.filter(m => m.retrain_needed);
            document.getElementById('mperf-retrain').textContent = needsRetrain.length > 0 ? `${needsRetrain.length} models` : 'None';
            document.getElementById('mperf-retrain').style.color = needsRetrain.length > 0 ? 'var(--orange)' : 'var(--accent)';

            // Leaderboard: best model
            const sorted = [...models].sort((a, b) => (b.accuracy || 0) - (a.accuracy || 0));
            if (sorted.length > 0) {
                document.getElementById('mperf-leader').textContent = sorted[0].name || sorted[0].model || '--';
            }

            // Calibration score
            const calScores = models.filter(m => m.calibration_error != null).map(m => m.calibration_error);
            const avgCal = calScores.length > 0 ? calScores.reduce((a, b) => a + b, 0) / calScores.length : 0;
            document.getElementById('mperf-calib').textContent = avgCal > 0 ? (avgCal * 100).toFixed(1) + '%' : '--';
        }

        // --- Model Leaderboard Table ---
        const leaderTbody = document.getElementById('model-perf-tbody');
        if (leaderTbody && accData && accData.models) {
            const models = (Array.isArray(accData.models) ? accData.models : Object.values(accData.models)).sort((a, b) => (b.accuracy || 0) - (a.accuracy || 0));
            if (models.length > 0) {
                leaderTbody.innerHTML = models.map((m, i) => `
                    <tr>
                        <td>${i + 1}</td>
                        <td><strong>${m.name || m.model || 'Unknown'}</strong></td>
                        <td>${m.accuracy ? (m.accuracy * 100).toFixed(1) + '%' : '--'}</td>
                        <td>${m.precision ? (m.precision * 100).toFixed(1) + '%' : '--'}</td>
                        <td>${m.recall ? (m.recall * 100).toFixed(1) + '%' : '--'}</td>
                        <td>${m.f1_score ? (m.f1_score * 100).toFixed(1) + '%' : '--'}</td>
                        <td>${m.total_trades || m.trades || 0}</td>
                        <td>${m.win_rate ? (m.win_rate * 100).toFixed(1) + '%' : '--'}</td>
                        <td><span class="badge ${m.status === 'active' ? 'badge-active' : 'badge-inactive'}">${m.status || 'active'}</span></td>
                    </tr>
                `).join('');
            } else {
                leaderTbody.innerHTML = '<tr><td colspan="9" class="empty-state">No model data available.</td></tr>';
            }
        }

        // --- Drift Detection Table ---
        const driftTbody = document.getElementById('model-drift-tbody');
        if (driftTbody && accData && accData.models) {
            const models = (Array.isArray(accData.models) ? accData.models : Object.values(accData.models)).filter(m => m.drift_score != null && m.drift_score > 0);
            if (models.length > 0) {
                driftTbody.innerHTML = models.map(m => `
                    <tr>
                        <td><strong>${m.name || m.model || 'Unknown'}</strong></td>
                        <td>${(m.drift_score * 100).toFixed(2)}%</td>
                        <td>${m.drift_type || 'concept'}</td>
                        <td>${m.drift_detected_at ? new Date(m.drift_detected_at).toLocaleString() : '--'}</td>
                        <td><span class="badge ${m.drift_severity === 'high' ? 'badge-danger' : m.drift_severity === 'medium' ? 'badge-warning' : 'badge-info'}">${m.drift_severity || 'low'}</span></td>
                        <td>${m.drift_action || 'monitor'}</td>
                    </tr>
                `).join('');
            } else {
                driftTbody.innerHTML = '<tr><td colspan="6" class="empty-state">No drift detected. All models stable.</td></tr>';
            }
        }

        // --- Feature Importance Table ---
        const featTbody = document.getElementById('model-features-tbody');
        if (featTbody && accData && accData.feature_importance) {
            const features = Object.entries(accData.feature_importance)
                .map(([name, info]) => ({ name, ...info }))
                .sort((a, b) => (b.importance || 0) - (a.importance || 0));
            if (features.length > 0) {
                featTbody.innerHTML = features.map(f => `
                    <tr>
                        <td><strong>${f.name}</strong></td>
                        <td>${(f.importance * 100).toFixed(1)}%</td>
                        <td>${f.stability ? (f.stability * 100).toFixed(1) + '%' : '--'}</td>
                        <td>${f.last_updated ? new Date(f.last_updated).toLocaleString() : '--'}</td>
                    </tr>
                `).join('');
            } else {
                featTbody.innerHTML = '<tr><td colspan="4" class="empty-state">No feature importance data available.</td></tr>';
            }
        }
    } catch(e) { console.error('Model performance load error:', e); }
}

async function loadAdminUsers() {
    try {
        const users = await apiGet('/api/v1/auth/admin/users');
        const tbody = document.getElementById('admin-users-tbody');
        if (!tbody) return;

        // Update stats
        document.getElementById('admin-total-users').textContent = users.length;
        document.getElementById('admin-pro-users').textContent = users.filter(u => u.plan === 'pro' || u.plan === 'enterprise').length;
        document.getElementById('admin-total-balance').textContent = '$' + users.reduce((s, u) => s + (u.balance || 0), 0).toLocaleString(undefined, {minimumFractionDigits: 2});
        document.getElementById('admin-total-exchanges').textContent = users.reduce((s, u) => s + (u.exchange_count || 0), 0);

        if (users.length > 0) {
            tbody.innerHTML = users.map(u => `
                <tr>
                    <td style="font-family:'JetBrains Mono',monospace;font-size:12px">${u.user_id || '-'}</td>
                    <td>${u.full_name || '-'}</td>
                    <td>${u.email || '-'}</td>
                    <td>
                        <select class="admin-plan-select" data-user-id="${u.user_id}" onchange="adminUpdateUser('${u.user_id}', 'plan', this.value)" style="padding:4px 8px;border-radius:6px;border:1px solid var(--border);background:var(--bg);color:var(--text-primary);font-size:12px">
                            <option value="free" ${u.plan === 'free' ? 'selected' : ''}>Free</option>
                            <option value="pro" ${u.plan === 'pro' ? 'selected' : ''}>Pro</option>
                            <option value="enterprise" ${u.plan === 'enterprise' ? 'selected' : ''}>Enterprise</option>
                        </select>
                    </td>
                    <td>
                        <select class="admin-role-select" data-user-id="${u.user_id}" onchange="adminUpdateUserRole('${u.user_id}', this.value)" style="padding:4px 8px;border-radius:6px;border:1px solid var(--border);background:var(--bg);color:var(--text-primary);font-size:12px">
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
                        <button class="admin-action-btn ${u.is_active !== false ? 'danger' : ''}" onclick="adminToggleUser('${u.user_id}', ${u.is_active !== false})">
                            ${u.is_active !== false ? 'Disable' : 'Enable'}
                        </button>
                    </td>
                </tr>
            `).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="9" class="empty-state">No users registered yet.</td></tr>';
        }
    } catch (e) {
        console.error('Failed to load admin users:', e);
    }
}

async function adminUpdateUser(userId, field, value) {
    try {
        const response = await fetch(`/api/v1/auth/admin/users/${userId}`, {
            method: 'PUT',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${accessToken}`
            },
            body: JSON.stringify({ [field]: value })
        });
        if (!response.ok) throw new Error('Failed to update');
        showNotification('User updated successfully');
    } catch (e) {
        showNotification('Failed to update user');
        loadAdminUsers(); // Reload to reset select
    }
}

async function adminToggleUser(userId, isCurrentlyActive) {
    const action = isCurrentlyActive ? 'disable' : 'enable';
    if (!confirm(`Are you sure you want to ${action} this user?`)) return;

    try {
        const response = await fetch(`/api/v1/auth/admin/users/${userId}`, {
            method: 'PUT',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${accessToken}`
            },
            body: JSON.stringify({ is_active: !isCurrentlyActive })
        });
        if (!response.ok) throw new Error('Failed to update');
        showNotification(`User ${action}d successfully`);
        loadAdminUsers();
    } catch (e) {
        showNotification('Failed to update user');
    }
}

async function adminUpdateUserRole(userId, newRole) {
    try {
        const response = await fetch(`/api/v1/auth/admin/users/${userId}/role`, {
            method: 'PUT',
            headers: {
                'Content-Type': 'application/json',
                'Authorization': `Bearer ${accessToken}`
            },
            body: JSON.stringify({ role: newRole })
        });
        if (!response.ok) {
            const errData = await response.json().catch(() => ({}));
            throw new Error(errData.detail || 'Failed to update role');
        }
        showNotification(`User role updated to ${newRole}`);
    } catch (e) {
        showNotification('Failed to update role: ' + e.message);
        loadAdminUsers(); // Reload to reset select
    }
}

// ============================================================
// ADMIN DASHBOARD DATA LOADING FUNCTIONS
// ============================================================

async function loadAdminExecutiveData() {
    try {
        const data = await apiGet('/api/v1/admin/executive');
        if (!data) return;
        document.getElementById('exec-revenue').textContent = data.total_revenue ? '$' + Number(data.total_revenue).toLocaleString() : '$0';
        document.getElementById('exec-active-users').textContent = data.active_users ?? '0';
        document.getElementById('exec-trades').textContent = data.total_trades ?? '0';
        document.getElementById('exec-ai-accuracy').textContent = data.ai_accuracy ? (data.ai_accuracy * 100).toFixed(1) + '%' : '0%';
        document.getElementById('exec-uptime').textContent = data.uptime ?? '--';
        document.getElementById('exec-models').textContent = data.active_models ?? '0';
    } catch (e) { console.error('Failed to load admin executive data:', e); }

    try {
        const activity = await apiGet('/api/v1/admin/activity');
        const tbody = document.getElementById('admin-activity-tbody');
        if (tbody && activity && activity.activities) {
            tbody.innerHTML = activity.activities.map(a => `
                <tr>
                    <td>${a.time ? new Date(a.time).toLocaleString() : '-'}</td>
                    <td>${a.user || '-'}</td>
                    <td>${a.action || '-'}</td>
                    <td><span class="badge ${a.status === 'success' ? 'badge-success' : a.status === 'failed' ? 'badge-danger' : 'badge-warning'}">${a.status || 'unknown'}</span></td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load admin activity:', e); }
}

async function loadAdminRevenueData() {
    try {
        const data = await apiGet('/api/v1/admin/revenue');
        if (!data) return;
        document.getElementById('rev-mrr').textContent = data.mrr ? '$' + Number(data.mrr).toLocaleString() : '$0';
        document.getElementById('rev-arr').textContent = data.arr ? '$' + Number(data.arr).toLocaleString() : '$0';
        document.getElementById('rev-churn').textContent = data.churn_rate ? (data.churn_rate * 100).toFixed(1) + '%' : '0%';
        document.getElementById('rev-growth').textContent = data.growth_rate ? (data.growth_rate * 100).toFixed(1) + '%' : '0%';
    } catch (e) { console.error('Failed to load admin revenue:', e); }

    try {
        const customers = await apiGet('/api/v1/admin/top-customers');
        const tbody = document.getElementById('admin-top-customers-tbody');
        if (tbody && customers && customers.customers) {
            tbody.innerHTML = customers.customers.map(c => `
                <tr>
                    <td>${c.name || c.email || '-'}</td>
                    <td>${c.plan || '-'}</td>
                    <td>$${Number(c.revenue || 0).toLocaleString()}</td>
                    <td>${c.trades || 0}</td>
                    <td>${c.since ? new Date(c.since).toLocaleDateString() : '-'}</td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load top customers:', e); }
}

async function loadAdminHealthData() {
    try {
        const data = await apiGet('/api/v1/admin/health');
        if (!data) return;
        const setHealth = (id, valId, pct) => {
            const el = document.getElementById(id);
            const valEl = document.getElementById(valId);
            if (el) el.style.width = Math.min(pct, 100) + '%';
            if (valEl) valEl.textContent = pct.toFixed(1) + '%';
        };
        setHealth('health-cpu', 'health-cpu-val', data.cpu ?? 0);
        setHealth('health-memory', 'health-memory-val', data.memory ?? 0);
        setHealth('health-db', 'health-db-val', data.database ?? 0);
        setHealth('health-api', 'health-api-val', data.api ?? 0);
        setHealth('health-storage', 'health-storage-val', data.storage ?? 0);
        setHealth('health-cache', 'health-cache-val', data.cache ?? 0);
    } catch (e) { console.error('Failed to load admin health:', e); }

    try {
        const exchanges = await apiGet('/api/v1/admin/exchange-status');
        const tbody = document.getElementById('admin-exchange-status-tbody');
        if (tbody && exchanges && exchanges.exchanges) {
            tbody.innerHTML = exchanges.exchanges.map(e => `
                <tr>
                    <td>${e.name || '-'}</td>
                    <td><span class="badge ${e.status === 'online' ? 'badge-success' : 'badge-danger'}">${e.status || 'unknown'}</span></td>
                    <td>${e.latency ? e.latency + 'ms' : '--'}</td>
                    <td>${e.rate_limit || '--'}</td>
                    <td>${e.last_sync ? new Date(e.last_sync).toLocaleString() : '--'}</td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load exchange status:', e); }
}

async function loadAdminSubscriptionsData() {
    try {
        const plans = await apiGet('/api/v1/admin/plans');
        const tbody = document.getElementById('admin-plans-tbody');
        if (tbody && plans && plans.plans) {
            tbody.innerHTML = plans.plans.map(p => `
                <tr>
                    <td><strong>${p.name || '-'}</strong></td>
                    <td>${p.subscribers || 0}</td>
                    <td>$${Number(p.price || 0).toFixed(2)}</td>
                    <td>$${Number(p.mrr || 0).toLocaleString()}</td>
                    <td><span class="badge ${p.active !== false ? 'badge-success' : 'badge-secondary'}">${p.active !== false ? 'Active' : 'Inactive'}</span></td>
                    <td><button class="admin-btn admin-btn-sm" onclick="showAdminToast('Edit plan: ${p.name}','info')">Edit</button></td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load plans:', e); }

    try {
        const payments = await apiGet('/api/v1/admin/payments');
        const tbody = document.getElementById('admin-payments-tbody');
        if (tbody && payments && payments.payments) {
            tbody.innerHTML = payments.payments.map(p => `
                <tr>
                    <td>${p.date ? new Date(p.date).toLocaleString() : '-'}</td>
                    <td>${p.user || '-'}</td>
                    <td>$${Number(p.amount || 0).toFixed(2)}</td>
                    <td>${p.currency || 'USD'}</td>
                    <td>${p.plan || '-'}</td>
                    <td>${p.method || '-'}</td>
                    <td><span class="badge ${p.status === 'completed' ? 'badge-success' : p.status === 'pending' ? 'badge-warning' : 'badge-danger'}">${p.status || 'unknown'}</span></td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load payments:', e); }
}

async function loadAdminCryptoPayments() {
    try {
        const data = await apiGet('/api/v1/admin/crypto-payments');
        const tbody = document.getElementById('admin-crypto-payments-tbody');
        if (tbody && data && data.payments) {
            tbody.innerHTML = data.payments.map(p => `
                <tr>
                    <td style="font-family:monospace;font-size:12px">${p.payment_id || p.id || '-'}</td>
                    <td>${p.user || '-'}</td>
                    <td>${p.plan || '-'}</td>
                    <td>${p.amount || '-'}</td>
                    <td>${p.currency || '-'}</td>
                    <td>${p.method || '-'}</td>
                    <td><span class="badge ${p.status === 'completed' ? 'badge-success' : p.status === 'pending' ? 'badge-warning' : 'badge-danger'}">${p.status || 'unknown'}</span></td>
                    <td>${p.created ? new Date(p.created).toLocaleString() : '-'}</td>
                    <td><button class="admin-btn admin-btn-sm" onclick="showAdminToast('Confirm payment','info')">Confirm</button></td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load crypto payments:', e); }
}

async function expireStaleCryptoPayments() {
    try {
        const result = await apiPost('/api/v1/admin/crypto-payments/expire', {});
        if (result && result.expired > 0) {
            showAdminToast('Expired ' + result.expired + ' stale payments', 'success');
        } else {
            showAdminToast('No stale payments to expire', 'info');
        }
        loadAdminCryptoPayments();
    } catch (e) {
        showAdminToast('Failed to expire payments: ' + e.message, 'error');
    }
}

async function loadAdminSupportData() {
    try {
        const data = await apiGet('/api/v1/admin/support');
        if (!data) return;
        document.getElementById('support-open').textContent = data.open_tickets ?? '0';
        document.getElementById('support-resolved').textContent = data.resolved_tickets ?? '0';
        document.getElementById('support-avg-time').textContent = data.avg_response_time ? data.avg_response_time + 'h' : '0h';
    } catch (e) { console.error('Failed to load support data:', e); }

    try {
        const tickets = await apiGet('/api/v1/admin/tickets');
        const tbody = document.getElementById('admin-tickets-tbody');
        if (tbody && tickets && tickets.tickets) {
            tbody.innerHTML = tickets.tickets.map(t => `
                <tr>
                    <td>${t.id || '-'}</td>
                    <td>${t.user || '-'}</td>
                    <td>${t.subject || '-'}</td>
                    <td><span class="badge ${t.priority === 'high' ? 'badge-danger' : t.priority === 'medium' ? 'badge-warning' : 'badge-info'}">${t.priority || 'normal'}</span></td>
                    <td><span class="badge ${t.status === 'open' ? 'badge-warning' : t.status === 'resolved' ? 'badge-success' : 'badge-secondary'}">${t.status || 'unknown'}</span></td>
                    <td>${t.created ? new Date(t.created).toLocaleString() : '-'}</td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load tickets:', e); }
}

async function loadAdminAiModelsData() {
    try {
        const data = await apiGet('/api/v1/predictions');
        if (!data) return;
        const modelWeights = data.ensemble?.model_weights || {};
        const modelEntries = Object.values(modelWeights);
        document.getElementById('models-active').textContent = modelEntries.length.toString();
        const accuracy = data.ensemble?.ensemble_accuracy?.overall_accuracy || 0;
        document.getElementById('models-accuracy').textContent = (accuracy * 100).toFixed(1) + '%';
        document.getElementById('models-drift').textContent = data.continuous_learning?.drift_alerts ?? '0';

        const tbody = document.getElementById('admin-models-tbody');
        if (tbody && modelEntries.length > 0) {
            tbody.innerHTML = modelEntries.map(m => `
                <tr>
                    <td><strong>${m.name || '-'}</strong></td>
                    <td>v${m.n_observations || '1'}</td>
                    <td>${m.accuracy ? (m.accuracy * 100).toFixed(1) + '%' : '--'}</td>
                    <td><span class="badge ${m.weight > 0 ? 'badge-success' : 'badge-secondary'}">${m.weight > 0 ? 'active' : 'inactive'}</span></td>
                    <td>${m.last_updated ? new Date(m.last_updated * 1000).toLocaleString() : '--'}</td>
                    <td>
                        <button class="admin-btn admin-btn-sm" onclick="showAdminToast('Retrain ${m.name}','info')">Retrain</button>
                        <button class="admin-btn admin-btn-sm" onclick="showAdminToast('Deploy ${m.name}','info')">Deploy</button>
                    </td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load AI models data:', e); }
}

async function loadAdminSignalsData() {
    try {
        const data = await apiGet('/api/v1/predictions');
        const tbody = document.getElementById('admin-signals-tbody');
        if (tbody && data && data.signals && Array.isArray(data.signals)) {
            tbody.innerHTML = data.signals.slice(0, 50).map(s => `
                <tr>
                    <td>${s.timestamp || s.time || '--'}</td>
                    <td>${s.symbol || '-'}</td>
                    <td><span class="badge ${s.signal === 'buy' ? 'badge-success' : s.signal === 'sell' ? 'badge-danger' : 'badge-info'}">${(s.signal || 'neutral').toUpperCase()}</span></td>
                    <td>${s.confidence ? (s.confidence * 100).toFixed(1) + '%' : '--'}</td>
                    <td>${s.model || 'ensemble'}</td>
                    <td><span class="badge ${s.outcome === 'correct' ? 'badge-success' : s.outcome === 'incorrect' ? 'badge-danger' : 'badge-secondary'}">${s.outcome || 'pending'}</span></td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load signals:', e); }
}

async function loadAdminStrategiesData() {
    try {
        const data = await apiGet('/api/v1/predictions');
        const tbody = document.getElementById('admin-strategies-tbody');
        const strategies = data?.strategies || [];
        if (tbody && strategies.length > 0) {
            tbody.innerHTML = strategies.map(s => `
                <tr>
                    <td><strong>${s.name || '-'}</strong></td>
                    <td><span class="badge ${s.direction !== 0 ? 'badge-success' : 'badge-secondary'}">${s.direction !== 0 ? 'Active' : 'Inactive'}</span></td>
                    <td>${s.confidence ? (s.confidence * 100).toFixed(1) + '%' : '--'}</td>
                    <td>${s.strength ? s.strength.toFixed(2) : '--'}</td>
                    <td>${s.weight ? (s.weight * 100).toFixed(1) + '%' : '--'}</td>
                    <td>${s.direction !== 0 ? 'Signaling' : 'Idle'}</td>
                    <td>
                        <button class="admin-btn admin-btn-sm" onclick="showAdminToast('Toggle ${s.name}','info')">Toggle</button>
                        <button class="admin-btn admin-btn-sm" onclick="showAdminToast('Configure ${s.name}','info')">Config</button>
                    </td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load admin strategies:', e); }
}

async function loadAdminMarketData() {
    try {
        const data = await apiGet('/api/v1/health/components');
        const tbody = document.getElementById('admin-datasources-tbody');
        if (tbody && data) {
            const entries = Object.entries(data).filter(([key]) => key !== 'status' && key !== 'timestamp');
            if (entries.length > 0) {
                tbody.innerHTML = entries.map(([name, comp]) => {
                    const details = comp.details || {};
                    const status = comp.status || 'unknown';
                    const latency = comp.elapsed_seconds ? (comp.elapsed_seconds * 1000).toFixed(0) : '--';
                    const lastUpdate = comp.timestamp ? new Date(comp.timestamp).toLocaleString() : '--';
                    const quality = status === 'healthy' ? 95 : status === 'degraded' ? 65 : 20;
                    return `
                        <tr>
                            <td><strong>${name}</strong></td>
                            <td>${details.type || 'component'}</td>
                            <td><span class="badge ${status === 'healthy' ? 'badge-success' : status === 'degraded' ? 'badge-warning' : 'badge-danger'}">${status}</span></td>
                            <td>${latency}ms</td>
                            <td>${lastUpdate}</td>
                            <td><span class="badge ${quality >= 90 ? 'badge-success' : quality >= 50 ? 'badge-warning' : 'badge-danger'}">${quality + '%'}</span></td>
                        </tr>
                    `;
                }).join('');
            }
        }
    } catch (e) { console.error('Failed to load data sources:', e); }
}

// ============================================================
// Admin: Exchanges Management
// ============================================================
async function loadAdminExchangesData() {
    try {
        const data = await apiGet('/api/v1/health/components');
        const tbody = document.getElementById('admin-exchanges-tbody');
        if (tbody && data) {
            const entries = Object.entries(data).filter(([key]) =>
                key.toLowerCase().includes('exchange') || key.toLowerCase().includes('binance') ||
                key.toLowerCase().includes('connector') || key.toLowerCase().includes('market')
            );
            if (entries.length > 0) {
                tbody.innerHTML = entries.map(([name, comp]) => {
                    const status = comp.status || 'unknown';
                    const latency = comp.elapsed_seconds ? (comp.elapsed_seconds * 1000).toFixed(0) : '--';
                    const healthScore = status === 'healthy' ? 95 : status === 'degraded' ? 65 : 20;
                    return `
                        <tr>
                            <td><strong>${name}</strong></td>
                            <td>${comp.details?.type || 'exchange'}</td>
                            <td><span class="badge ${status === 'healthy' ? 'badge-success' : 'badge-danger'}">${status}</span></td>
                            <td>${comp.details?.pairs || '--'}</td>
                            <td>${latency}ms</td>
                            <td>${comp.timestamp ? new Date(comp.timestamp).toLocaleString() : '--'}</td>
                            <td>
                                <button class="admin-btn admin-btn-sm" onclick="alert('Sync triggered for ${name}')">Sync</button>
                                <button class="admin-btn admin-btn-sm admin-btn-danger" onclick="alert('Remove ${name}?')">Remove</button>
                            </td>
                        </tr>
                    `;
                }).join('');
            }
        }
    } catch (e) { console.error('Failed to load exchanges:', e); }
}

// ============================================================
// Admin: Webhooks
// ============================================================
async function loadAdminWebhooksData() {
    try {
        const webhooks = await apiGet('/api/v1/admin/webhooks');
        const tbody = document.getElementById('admin-webhooks-tbody');
        if (tbody && webhooks && webhooks.webhooks) {
            tbody.innerHTML = webhooks.webhooks.map(w => `
                <tr>
                    <td>${w.name || '-'}</td>
                    <td><code>${w.url || '-'}</code></td>
                    <td><span class="badge ${w.active ? 'badge-success' : 'badge-secondary'}">${w.active ? 'Active' : 'Inactive'}</span></td>
                    <td>${w.events ? w.events.join(', ') : '--'}</td>
                    <td>${w.last_triggered ? new Date(w.last_triggered).toLocaleString() : 'Never'}</td>
                    <td>${w.success_count ?? '--'}/${w.failure_count ?? '--'}</td>
                    <td>
                        <button class="admin-btn admin-btn-sm" onclick="alert('Test webhook: ${w.name}')">Test</button>
                        <button class="admin-btn admin-btn-sm admin-btn-danger" onclick="alert('Delete webhook: ${w.name}')">Delete</button>
                    </td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load webhooks:', e); }
}

// ============================================================
// Admin: Logs
// ============================================================
async function loadAdminLogsData() {
    try {
        const level = document.getElementById('admin-log-level')?.value || 'all';
        const category = document.getElementById('admin-log-category')?.value || 'all';
        const logs = await apiGet(`/api/v1/admin/logs?level=${level}&category=${category}`);
        const tbody = document.getElementById('admin-logs-tbody');
        if (tbody && logs && logs.logs) {
            tbody.innerHTML = logs.logs.map(l => `
                <tr>
                    <td><span class="badge ${l.level === 'error' ? 'badge-danger' : l.level === 'warn' ? 'badge-warning' : 'badge-info'}">${l.level || '-'}</span></td>
                    <td>${l.timestamp ? new Date(l.timestamp).toLocaleString() : '--'}</td>
                    <td>${l.category || '-'}</td>
                    <td>${l.message || '-'}</td>
                    <td>${l.source || '--'}</td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load logs:', e); }
}

// ============================================================
// Admin: Backup
// ============================================================
async function loadAdminBackupData() {
    try {
        const data = await apiGet('/api/v1/admin/backup');
        if (data) {
            const setStat = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val ?? '--'; };
            setStat('backup-total', data.total_backups);
            setStat('backup-latest', data.latest_backup ? new Date(data.latest_backup).toLocaleString() : 'Never');
            setStat('backup-size', data.total_size ? (data.total_size / 1048576).toFixed(1) + ' MB' : '--');
            setStat('backup-status', data.last_status || '--');
        }
    } catch (e) { console.error('Failed to load backup data:', e); }
    try {
        const backups = await apiGet('/api/v1/admin/backup/history');
        const tbody = document.getElementById('admin-backups-tbody');
        if (tbody && backups && backups.backups) {
            tbody.innerHTML = backups.backups.map(b => `
                <tr>
                    <td>${b.id || '-'}</td>
                    <td>${b.filename || '-'}</td>
                    <td>${b.size ? (b.size / 1048576).toFixed(1) + ' MB' : '--'}</td>
                    <td><span class="badge ${b.status === 'completed' ? 'badge-success' : b.status === 'failed' ? 'badge-danger' : 'badge-warning'}">${b.status || 'unknown'}</span></td>
                    <td>${b.created_at ? new Date(b.created_at).toLocaleString() : '--'}</td>
                    <td>
                        <button class="admin-btn admin-btn-sm" onclick="alert('Restore backup: ${b.id}')">Restore</button>
                        <button class="admin-btn admin-btn-sm admin-btn-danger" onclick="alert('Delete backup: ${b.id}')">Delete</button>
                    </td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load backup history:', e); }
}

async function triggerBackup() {
    if (!confirm('Create a new system backup?')) return;
    try {
        const result = await apiPost('/api/v1/admin/backup/create', {});
        if (result && result.status === 'started') {
            showAdminToast('Backup started successfully', 'success');
            loadAdminBackupData();
        } else {
            showAdminToast('Failed to start backup', 'error');
        }
    } catch (e) {
        console.error('Backup trigger error:', e);
        showAdminToast('Backup error: ' + (e.message || 'Unknown'), 'error');
    }
}

// ============================================================
// Admin: Security
// ============================================================
async function loadAdminSecurityData() {
    try {
        const data = await apiGet('/api/v1/admin/security');
        if (data) {
            const setStat = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val ?? '--'; };
            setStat('sec-active-sessions', data.active_sessions);
            setStat('sec-failed-logins', data.failed_logins_24h);
            setStat('sec-mfa-enabled', data.mfa_enabled_count);
            setStat('sec-blocked-ips', data.blocked_ips);
        }
    } catch (e) { console.error('Failed to load security data:', e); }
    try {
        const events = await apiGet('/api/v1/admin/security/events');
        const tbody = document.getElementById('admin-security-tbody');
        if (tbody && events && events.events) {
            tbody.innerHTML = events.events.map(ev => `
                <tr>
                    <td>${ev.timestamp ? new Date(ev.timestamp).toLocaleString() : '--'}</td>
                    <td><span class="badge ${ev.severity === 'critical' || ev.severity === 'high' ? 'badge-danger' : ev.severity === 'medium' ? 'badge-warning' : 'badge-info'}">${ev.severity || '-'}</span></td>
                    <td>${ev.type || '-'}</td>
                    <td>${ev.source || '--'}</td>
                    <td>${ev.details || '--'}</td>
                    <td>${ev.user || '--'}</td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load security events:', e); }
}

// ============================================================
// Admin: Audit
// ============================================================
async function loadAdminAuditData() {
    try {
        const category = document.getElementById('admin-audit-category')?.value || 'all';
        const audits = await apiGet(`/api/v1/admin/audit?category=${category}`);
        const tbody = document.getElementById('admin-audit-tbody');
        if (tbody && audits && audits.audits) {
            tbody.innerHTML = audits.audits.map(a => `
                <tr>
                    <td>${a.timestamp ? new Date(a.timestamp).toLocaleString() : '--'}</td>
                    <td>${a.user || '-'}</td>
                    <td><span class="badge badge-info">${a.action || '-'}</span></td>
                    <td>${a.category || '-'}</td>
                    <td>${a.details || '--'}</td>
                    <td>${a.ip_address || '--'}</td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load audit data:', e); }
}

// ============================================================
// Admin: Content Management
// ============================================================
async function loadAdminContentData() {
    try {
        const [annRes, helpRes] = await Promise.allSettled([
            apiGet('/api/v1/admin/content/announcements'),
            apiGet('/api/v1/admin/content/help-articles')
        ]);
        if (annRes.status === 'fulfilled' && annRes.value && annRes.value.announcements) {
            const tbody = document.getElementById('admin-announcements-tbody');
            if (tbody) {
                tbody.innerHTML = annRes.value.announcements.map(a => `
                    <tr>
                        <td>${a.title || '-'}</td>
                        <td>${a.excerpt || '--'}</td>
                        <td><span class="badge ${a.published ? 'badge-success' : 'badge-warning'}">${a.published ? 'Published' : 'Draft'}</span></td>
                        <td>${a.author || '--'}</td>
                        <td>${a.created_at ? new Date(a.created_at).toLocaleDateString() : '--'}</td>
                        <td>
                            <button class="admin-btn admin-btn-sm" onclick="alert('Edit: ${a.title}')">Edit</button>
                            <button class="admin-btn admin-btn-sm admin-btn-danger" onclick="alert('Delete: ${a.title}')">Delete</button>
                        </td>
                    </tr>
                `).join('');
            }
        }
        if (helpRes.status === 'fulfilled' && helpRes.value && helpRes.value.articles) {
            const tbody = document.getElementById('admin-help-articles-tbody');
            if (tbody) {
                tbody.innerHTML = helpRes.value.articles.map(a => `
                    <tr>
                        <td>${a.title || '-'}</td>
                        <td>${a.category || '-'}</td>
                        <td>${a.views ?? '--'} views</td>
                        <td>${a.helpful_count ?? '--'} helpful</td>
                        <td>${a.updated_at ? new Date(a.updated_at).toLocaleDateString() : '--'}</td>
                        <td>
                            <button class="admin-btn admin-btn-sm" onclick="alert('Edit article: ${a.title}')">Edit</button>
                        </td>
                    </tr>
                `).join('');
            }
        }
    } catch (e) { console.error('Failed to load content data:', e); }
}

// ============================================================
// Admin: Developer
// ============================================================
async function loadAdminDeveloperData() {
    try {
        const data = await apiGet('/api/v1/admin/developer');
        if (data) {
            const setStat = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val ?? '--'; };
            setStat('dev-api-calls', data.api_calls_24h?.toLocaleString());
            setStat('dev-avg-latency', data.avg_latency_ms ? data.avg_latency_ms + 'ms' : '--');
            setStat('dev-error-rate', data.error_rate != null ? data.error_rate.toFixed(2) + '%' : '--');
            setStat('dev-uptime', data.uptime != null ? data.uptime.toFixed(2) + '%' : '--');
        }
    } catch (e) { console.error('Failed to load developer data:', e); }
    try {
        const [flagsRes, deploysRes] = await Promise.allSettled([
            apiGet('/api/v1/admin/developer/feature-flags'),
            apiGet('/api/v1/admin/developer/deployments')
        ]);
        if (flagsRes.status === 'fulfilled' && flagsRes.value && flagsRes.value.flags) {
            const tbody = document.getElementById('admin-feature-flags-tbody');
            if (tbody) {
                tbody.innerHTML = flagsRes.value.flags.map(f => `
                    <tr>
                        <td><code>${f.key || '-'}</code></td>
                        <td>${f.description || '--'}</td>
                        <td><span class="badge ${f.enabled ? 'badge-success' : 'badge-secondary'}">${f.enabled ? 'Enabled' : 'Disabled'}</span></td>
                        <td>${f.updated_at ? new Date(f.updated_at).toLocaleString() : '--'}</td>
                        <td>
                            <button class="admin-btn admin-btn-sm" onclick="alert('Toggle flag: ${f.key}')">Toggle</button>
                        </td>
                    </tr>
                `).join('');
            }
        }
        if (deploysRes.status === 'fulfilled' && deploysRes.value && deploysRes.value.deployments) {
            const tbody = document.getElementById('admin-deployments-tbody');
            if (tbody) {
                tbody.innerHTML = deploysRes.value.deployments.map(d => `
                    <tr>
                        <td>${d.version || '-'}</td>
                        <td>${d.environment || '-'}</td>
                        <td><span class="badge ${d.status === 'success' ? 'badge-success' : d.status === 'failed' ? 'badge-danger' : 'badge-warning'}">${d.status || 'unknown'}</span></td>
                        <td>${d.commit || '--'}</td>
                        <td>${d.deployed_at ? new Date(d.deployed_at).toLocaleString() : '--'}</td>
                        <td>${d.deployed_by || '--'}</td>
                    </tr>
                `).join('');
            }
        }
    } catch (e) { console.error('Failed to load developer details:', e); }
}

// ============================================================
// Admin: Settings
// ============================================================
async function loadAdminSettingsData() {
    try {
        const profile = await apiGet('/api/v1/admin/settings/profile');
        if (profile) {
            const nameEl = document.getElementById('admin-profile-name');
            const emailEl = document.getElementById('admin-profile-email');
            if (nameEl) nameEl.value = profile.name || '';
            if (emailEl) emailEl.value = profile.email || '';
        }
    } catch (e) { console.error('Failed to load admin settings:', e); }
    try {
        const notif = await apiGet('/api/v1/admin/settings/notifications');
        if (notif) {
            const setCheck = (id, val) => { const el = document.getElementById(id); if (el) el.checked = !!val; };
            setCheck('admin-notif-errors', notif.error_alerts);
            setCheck('admin-notif-backup', notif.backup_notifications);
            setCheck('admin-notif-users', notif.user_registrations);
            setCheck('admin-notif-security', notif.security_alerts);
        }
    } catch (e) { console.error('Failed to load notification settings:', e); }
}

async function handleAdminUpdateProfile(event) {
    event.preventDefault();
    const name = document.getElementById('admin-profile-name')?.value;
    const email = document.getElementById('admin-profile-email')?.value;
    try {
        const result = await apiPut('/api/v1/admin/settings/profile', { name, email });
        if (result && result.status === 'updated') {
            showAdminToast('Profile updated successfully', 'success');
        } else {
            showAdminToast('Failed to update profile', 'error');
        }
    } catch (e) {
        console.error('Profile update error:', e);
        showAdminToast('Error: ' + (e.message || 'Unknown'), 'error');
    }
}

async function handleAdminUpdateNotif(event) {
    event.preventDefault();
    const payload = {
        error_alerts: document.getElementById('admin-notif-errors')?.checked || false,
        backup_notifications: document.getElementById('admin-notif-backup')?.checked || false,
        user_registrations: document.getElementById('admin-notif-users')?.checked || false,
        security_alerts: document.getElementById('admin-notif-security')?.checked || false
    };
    try {
        const result = await apiPut('/api/v1/admin/settings/notifications', payload);
        if (result && result.status === 'updated') {
            showAdminToast('Notification preferences saved', 'success');
        } else {
            showAdminToast('Failed to save preferences', 'error');
        }
    } catch (e) {
        console.error('Notif update error:', e);
        showAdminToast('Error: ' + (e.message || 'Unknown'), 'error');
    }
}

function applyAdminTheme(theme) {
    document.documentElement.setAttribute('data-theme', theme);
    localStorage.setItem('admin-theme', theme);
    showAdminToast('Theme changed to ' + theme, 'success');
}

// ============================================================
// Admin: News Management
// ============================================================
async function loadAdminNewsData() {
    try {
        const data = await apiGet('/api/v1/admin/news');
        if (data) {
            const setStat = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val ?? '--'; };
            setStat('news-total', data.total_articles);
            setStat('news-published', data.published_count);
            setStat('news-sources', data.source_count);
            setStat('news-avg-score', data.avg_relevance_score != null ? data.avg_relevance_score.toFixed(1) : '--');
        }
    } catch (e) { console.error('Failed to load news data:', e); }
    try {
        const articles = await apiGet('/api/v1/admin/news/articles');
        const tbody = document.getElementById('admin-news-tbody');
        if (tbody && articles && articles.articles) {
            tbody.innerHTML = articles.articles.map(a => `
                <tr>
                    <td>${a.title || '-'}</td>
                    <td>${a.source || '-'}</td>
                    <td><span class="badge ${a.sentiment === 'positive' ? 'badge-success' : a.sentiment === 'negative' ? 'badge-danger' : 'badge-secondary'}">${a.sentiment || 'neutral'}</span></td>
                    <td>${a.relevance_score != null ? a.relevance_score.toFixed(1) : '--'}</td>
                    <td>${a.published_at ? new Date(a.published_at).toLocaleString() : '--'}</td>
                    <td>
                        <button class="admin-btn admin-btn-sm" onclick="alert('View: ${a.title}')">View</button>
                        <button class="admin-btn admin-btn-sm admin-btn-danger" onclick="alert('Remove: ${a.title}')">Remove</button>
                    </td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load news articles:', e); }
}

// ============================================================
// Admin: Whale Monitoring
// ============================================================
async function loadAdminWhaleData() {
    try {
        const data = await apiGet('/api/v1/admin/whale');
        if (data) {
            const setStat = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val ?? '--'; };
            setStat('whale-total-tx', data.total_transactions_24h?.toLocaleString());
            setStat('whale-large-tx', data.large_transactions_24h?.toLocaleString());
            setStat('whale-volume', data.total_volume_24h ? '$' + parseFloat(data.total_volume_24h).toLocaleString() : '--');
            setStat('whale-alerts', data.active_alerts);
        }
    } catch (e) { console.error('Failed to load whale data:', e); }
    try {
        const txs = await apiGet('/api/v1/admin/whale/transactions');
        const tbody = document.getElementById('admin-whale-tbody');
        if (tbody && txs && txs.transactions) {
            tbody.innerHTML = txs.transactions.map(tx => `
                <tr>
                    <td>${tx.timestamp ? new Date(tx.timestamp).toLocaleString() : '--'}</td>
                    <td>${tx.symbol || '-'}</td>
                    <td><span class="badge ${tx.side === 'buy' ? 'badge-success' : 'badge-danger'}">${(tx.side || 'unknown').toUpperCase()}</span></td>
                    <td>${tx.quantity ? parseFloat(tx.quantity).toLocaleString() : '--'}</td>
                    <td>${tx.value_usd ? '$' + parseFloat(tx.value_usd).toLocaleString() : '--'}</td>
                    <td>${tx.exchange || '--'}</td>
                    <td>${tx.wallet_address ? '<code>' + tx.wallet_address.substring(0, 10) + '...</code>' : '--'}</td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load whale transactions:', e); }
}

// ============================================================
// Admin: Risk Configuration
// ============================================================
async function loadAdminRiskConfigData() {
    try {
        const data = await apiGet('/api/v1/admin/risk');
        if (data) {
            const setStat = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val ?? '--'; };
            setStat('risk-active-rules', data.active_rules);
            setStat('risk-triggered', data.triggered_24h);
            setStat('risk-max-dd', data.max_drawdown != null ? data.max_drawdown.toFixed(1) + '%' : '--');
            setStat('risk-var', data.var_95 != null ? (data.var_95 * 100).toFixed(2) + '%' : '--');
        }
    } catch (e) { console.error('Failed to load risk config:', e); }
    try {
        const [paramsRes, stressRes] = await Promise.allSettled([
            apiGet('/api/v1/admin/risk/params'),
            apiGet('/api/v1/admin/risk/stress-tests')
        ]);
        if (paramsRes.status === 'fulfilled' && paramsRes.value && paramsRes.value.params) {
            const tbody = document.getElementById('admin-risk-params-tbody');
            if (tbody) {
                tbody.innerHTML = paramsRes.value.params.map(p => `
                    <tr>
                        <td><strong>${p.name || '-'}</strong></td>
                        <td>${p.description || '--'}</td>
                        <td><code>${p.value ?? '--'}</code></td>
                        <td>${p.unit || '--'}</td>
                        <td>${p.updated_at ? new Date(p.updated_at).toLocaleString() : '--'}</td>
                        <td>
                            <button class="admin-btn admin-btn-sm" onclick="alert('Edit param: ${p.name}')">Edit</button>
                        </td>
                    </tr>
                `).join('');
            }
        }
        if (stressRes.status === 'fulfilled' && stressRes.value && stressRes.value.tests) {
            const tbody = document.getElementById('admin-stress-test-tbody');
            if (tbody) {
                tbody.innerHTML = stressRes.value.tests.map(t => `
                    <tr>
                        <td>${t.name || '-'}</td>
                        <td>${t.scenario || '--'}</td>
                        <td><span class="badge ${t.status === 'passed' ? 'badge-success' : t.status === 'failed' ? 'badge-danger' : 'badge-warning'}">${t.status || 'unknown'}</span></td>
                        <td>${t.impact ? t.impact.toFixed(2) + '%' : '--'}</td>
                        <td>${t.executed_at ? new Date(t.executed_at).toLocaleString() : '--'}</td>
                        <td>
                            <button class="admin-btn admin-btn-sm" onclick="alert('Run test: ${t.name}')">Run</button>
                        </td>
                    </tr>
                `).join('');
            }
        }
    } catch (e) { console.error('Failed to load risk details:', e); }
}

// ============================================================
// Admin: Alert Management
// ============================================================
async function loadAdminAlertsData() {
    try {
        const data = await apiGet('/api/v1/admin/alerts');
        if (data) {
            const setStat = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val ?? '--'; };
            setStat('admin-alerts-total', data.total_alerts);
            setStat('admin-alerts-critical', data.critical_count);
            setStat('admin-alerts-warning', data.warning_count);
            setStat('admin-alerts-info', data.info_count);
        }
    } catch (e) { console.error('Failed to load admin alerts:', e); }
    try {
        const rules = await apiGet('/api/v1/admin/alerts/rules');
        const tbody = document.getElementById('admin-alerts-tbody');
        if (tbody && rules && rules.rules) {
            tbody.innerHTML = rules.rules.map(r => `
                <tr>
                    <td>${r.name || '-'}</td>
                    <td>${r.condition || '--'}</td>
                    <td><span class="badge ${r.severity === 'critical' ? 'badge-danger' : r.severity === 'warning' ? 'badge-warning' : 'badge-info'}">${r.severity || 'info'}</span></td>
                    <td><span class="badge ${r.enabled ? 'badge-success' : 'badge-secondary'}">${r.enabled ? 'Enabled' : 'Disabled'}</span></td>
                    <td>${r.last_triggered ? new Date(r.last_triggered).toLocaleString() : 'Never'}</td>
                    <td>
                        <button class="admin-btn admin-btn-sm" onclick="alert('Toggle rule: ${r.name}')">Toggle</button>
                        <button class="admin-btn admin-btn-sm admin-btn-danger" onclick="alert('Delete rule: ${r.name}')">Delete</button>
                    </td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load alert rules:', e); }
}

// ============================================================
// Admin: API Gateway
// ============================================================
async function loadAdminApiGatewayData() {
    try {
        const data = await apiGet('/api/v1/admin/api-gateway');
        if (data) {
            const setStat = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val ?? '--'; };
            setStat('gw-total-keys', data.total_keys);
            setStat('gw-active-keys', data.active_keys);
            setStat('gw-requests-24h', data.requests_24h?.toLocaleString());
            setStat('gw-rate-limited', data.rate_limited_24h?.toLocaleString());
        }
    } catch (e) { console.error('Failed to load API gateway data:', e); }
    try {
        const keys = await apiGet('/api/v1/admin/api-gateway/keys');
        const tbody = document.getElementById('admin-apigateway-tbody');
        if (tbody && keys && keys.keys) {
            tbody.innerHTML = keys.keys.map(k => `
                <tr>
                    <td><code>${k.key_id || '-'}</code></td>
                    <td>${k.name || '-'}</td>
                    <td>${k.user || '--'}</td>
                    <td><span class="badge ${k.active ? 'badge-success' : 'badge-danger'}">${k.active ? 'Active' : 'Revoked'}</span></td>
                    <td>${k.requests_24h ?? '--'}</td>
                    <td>${k.last_used ? new Date(k.last_used).toLocaleString() : 'Never'}</td>
                    <td>${k.created_at ? new Date(k.created_at).toLocaleDateString() : '--'}</td>
                    <td>
                        <button class="admin-btn admin-btn-sm admin-btn-danger" onclick="alert('Revoke key: ${k.key_id}')">Revoke</button>
                    </td>
                </tr>
            `).join('');
        }
    } catch (e) { console.error('Failed to load API keys:', e); }
}

// ============================================================
// Admin: Analytics
// ============================================================
async function loadAdminAnalyticsData() {
    try {
        const data = await apiGet('/api/v1/admin/analytics');
        if (data) {
            const setStat = (id, val) => { const el = document.getElementById(id); if (el) el.textContent = val ?? '--'; };
            setStat('analytics-page-views', data.page_views_30d?.toLocaleString());
            setStat('analytics-unique-users', data.unique_users_30d?.toLocaleString());
            setStat('analytics-bounce-rate', data.bounce_rate != null ? data.bounce_rate.toFixed(1) + '%' : '--');
            setStat('analytics-avg-session', data.avg_session_minutes != null ? data.avg_session_minutes.toFixed(1) + ' min' : '--');
        }
    } catch (e) { console.error('Failed to load analytics data:', e); }
    try {
        const pageViews = await apiGet('/api/v1/admin/analytics/page-views');
        const tbody = document.getElementById('admin-analytics-tbody');
        if (tbody && pageViews && pageViews.page_views) {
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
        }
    } catch (e) { console.error('Failed to load page views:', e); }
}

// ============================================================
// Admin: Toast Notification Helper
// ============================================================
function showAdminToast(message, type) {
    const container = document.getElementById('admin-toast-container') || (function() {
        const c = document.createElement('div');
        c.id = 'admin-toast-container';
        c.style.cssText = 'position:fixed;top:20px;right:20px;z-index:9999;display:flex;flex-direction:column;gap:8px;';
        document.body.appendChild(c);
        return c;
    })();
    const toast = document.createElement('div');
    toast.style.cssText = 'padding:12px 20px;border-radius:6px;color:#fff;font-size:14px;box-shadow:0 4px 12px rgba(0,0,0,0.15);animation:slideIn 0.3s ease;background:' + (type === 'error' ? '#e74c3c' : type === 'warning' ? '#f39c12' : '#2ecc71') + ';';
    toast.textContent = message;
    container.appendChild(toast);
    setTimeout(() => {
        toast.style.opacity = '0';
        toast.style.transition = 'opacity 0.3s';
        setTimeout(() => toast.remove(), 300);
    }, 3000);
}

async function simulateExecution(algoType) {
    const symbol = prompt('Enter symbol to simulate (e.g., BTCUSDT):', 'BTCUSDT');
    if (!symbol) return;
    const side = confirm('Click OK for BUY, Cancel for SELL') ? 'buy' : 'sell';
    const quantity = prompt('Enter quantity:', '0.1');
    if (!quantity) return;

    try {
        const result = await apiPost('/api/v1/engine/execution/simulate', {
            symbol: symbol.toUpperCase(),
            side: side,
            quantity: parseFloat(quantity),
            algorithm: algoType,
            slices: 5,
            interval: 10
        });

        if (result && result.algorithm) {
            const r = result;
            const msg = [
                `📊 Execution Simulation: ${r.algorithm}`,
                `Symbol: ${r.symbol} | Side: ${r.side}`,
                `Total: ${r.total_quantity} → Filled: ${r.total_filled} (${r.fill_rate || 0}%)`,
                `Avg Price: $${r.average_price?.toFixed(2) || 'N/A'}`,
                `Total Cost: $${r.total_cost?.toFixed(2) || 'N/A'}`,
                `Slices: ${r.slices_count || r.slices} | Time: ${r.execution_time_seconds || 'N/A'}s`,
                r.slices && r.slices.length > 0 ? `\nSlice Details:\n${r.slices.map((s, i) =>
                    `  #${i+1}: $${s.price?.toFixed(2) || 'N/A'} x ${s.filled_size || s.size || 0} (slippage: ${s.slippage_bps != null ? s.slippage_bps.toFixed(1) + ' bps' : 'N/A'})`
                ).join('\n')}` : ''
            ].join('\n');
            alert(msg);
        } else {
            alert('Simulation completed but no report returned.');
        }
    } catch (e) {
        console.error('Execution simulation error:', e);
        alert('Simulation failed: ' + (e.message || 'Unknown error'));
    }
}

// ============================================================
// Marketplace Functions
// ============================================================

async function loadMarketplaceData() {
    try {
        const category = document.getElementById('mp-category')?.value || 'all';
        const sort = document.getElementById('mp-sort')?.value || 'rating';
        const [strategiesRes, myStrategiesRes] = await Promise.allSettled([
            apiGet(`/api/v1/marketplace/strategies?category=${category}&sort_by=${sort}`),
            apiGet('/api/v1/marketplace/my-strategies')
        ]);

        // Strategies grid
        const grid = document.getElementById('marketplace-grid');
        if (strategiesRes.status === 'fulfilled' && strategiesRes.value && strategiesRes.value.strategies) {
            const strategies = strategiesRes.value.strategies;
            grid.innerHTML = strategies.map(s => {
                const rating = s.rating || 0;
                const users = s.users || 0;
                const winRate = s.win_rate || 0;
                return `<div class="marketplace-card">
                    <div class="mp-card-header">
                        <h3>${s.name || '—'}</h3>
                        <span class="mp-price">${s.price ? '$' + s.price : 'Free'}</span>
                    </div>
                    <p>${s.description || ''}</p>
                    <div class="mp-meta">
                        <span>⭐ ${rating.toFixed(1)}</span>
                        <span>${users >= 1000 ? (users / 1000).toFixed(1) + 'k' : users} users</span>
                        <span>${(winRate * 100).toFixed(0)}% win rate</span>
                    </div>
                    <div style="display:flex;gap:6px;margin-top:8px;">
                        <button class="btn btn-sm btn-primary" onclick="purchaseStrategy('${s.id}')"><i class="fas fa-shopping-cart"></i> Purchase</button>
                        <button class="btn btn-sm btn-outline" onclick="viewStrategyDetails('${s.id}')">Details</button>
                    </div>
                </div>`;
            }).join('');
        } else {
            grid.innerHTML = '<p style="color:var(--text-muted);text-align:center;padding:40px;">Failed to load marketplace strategies</p>';
        }

        // My strategies table
        const myTbody = document.getElementById('mp-my-strategies-tbody');
        if (myStrategiesRes.status === 'fulfilled' && myStrategiesRes.value && myStrategiesRes.value.strategies) {
            const myStrategies = myStrategiesRes.value.strategies;
            myTbody.innerHTML = myStrategies.map(s => `<tr>
                <td><strong>${s.name || '—'}</strong></td>
                <td>${s.category || '—'}</td>
                <td>${s.price ? '$' + s.price : 'Free'}</td>
                <td>⭐ ${(s.rating || 0).toFixed(1)}</td>
                <td>${s.deployed ? '<span style="color:var(--accent);">Yes</span>' : '<span style="color:var(--text-muted);">No</span>'}</td>
                <td>
                    ${s.deployed
                        ? `<button class="btn btn-sm btn-outline" onclick="undeployStrategy('${s.id}')"><i class="fas fa-stop"></i> Undeploy</button>`
                        : `<button class="btn btn-sm btn-primary" onclick="deployStrategy('${s.id}')"><i class="fas fa-play"></i> Deploy</button>`
                    }
                </td>
            </tr>`).join('');
        } else {
            myTbody.innerHTML = '<tr><td colspan="6" class="table-empty">No purchased strategies yet</td></tr>';
        }
    } catch (e) {
        console.error('Marketplace data error:', e);
    }
}

async function purchaseStrategy(strategyId) {
    if (!confirm('Purchase this strategy?')) return;
    try {
        const result = await apiPost('/api/v1/marketplace/purchase', { strategy_id: strategyId });
        if (result && result.status === 'purchased') {
            alert('Strategy purchased successfully!');
            loadMarketplaceData();
        } else {
            alert('Failed to purchase strategy');
        }
    } catch (e) {
        alert('Error: ' + (e.message || 'Unknown error'));
    }
}

async function deployStrategy(strategyId) {
    try {
        const result = await apiPost('/api/v1/marketplace/deploy', { strategy_id: strategyId });
        if (result && result.status === 'deployed') {
            alert('Strategy deployed!');
            loadMarketplaceData();
        } else {
            alert('Failed to deploy strategy');
        }
    } catch (e) {
        alert('Error: ' + (e.message || 'Unknown error'));
    }
}

async function undeployStrategy(strategyId) {
    try {
        const result = await apiPost('/api/v1/marketplace/undeploy', { strategy_id: strategyId });
        if (result && result.status === 'undeployed') {
            alert('Strategy undeployed');
            loadMarketplaceData();
        } else {
            alert('Failed to undeploy strategy');
        }
    } catch (e) {
        alert('Error: ' + (e.message || 'Unknown error'));
    }
}

async function viewStrategyDetails(strategyId) {
    try {
        const data = await apiGet(`/api/v1/marketplace/strategies/${strategyId}`);
        if (data && data.strategy) {
            const s = data.strategy;
            alert(`Strategy: ${s.name}\nCategory: ${s.category}\nPrice: $${s.price}\nRating: ⭐ ${s.rating}\nUsers: ${s.users}\nWin Rate: ${(s.win_rate * 100).toFixed(0)}%\n\n${s.description}`);
        }
    } catch (e) {
        alert('Failed to load strategy details');
    }
}

// ============================================================
// Revenue Sharing Dashboard Functions
// ============================================================

async function loadRevenueData() {
    const userId = document.getElementById('user-id')?.textContent?.trim() || 'anonymous';
    await Promise.allSettled([
        loadAuthorRevenueSummary(userId),
        loadAuthorRevenueRecords(userId),
        loadAuthorPayouts(userId),
        loadReferralData(userId),
    ]);
}

async function loadAuthorRevenueSummary(authorId) {
    try {
        const summary = await apiGet(`/api/v1/revenue/authors/${authorId}/summary`);
        if (summary) {
            document.getElementById('rev-total').textContent = summary.total_revenue != null ? '$' + summary.total_revenue.toFixed(2) : '—';
            document.getElementById('rev-pending').textContent = summary.pending_balance != null ? '$' + summary.pending_balance.toFixed(2) : '—';
            document.getElementById('rev-sales').textContent = summary.total_sales != null ? summary.total_sales : '—';
            document.getElementById('rev-referral').textContent = summary.referral_earnings != null ? '$' + summary.referral_earnings.toFixed(2) : '—';
        }
    } catch (e) {
        console.error('Revenue summary error:', e);
    }
}

async function loadAuthorRevenueRecords(authorId) {
    try {
        const records = await apiGet(`/api/v1/revenue/authors/${authorId}/records`);
        const tbody = document.getElementById('rev-records-tbody');
        if (records && records.length > 0) {
            tbody.innerHTML = records.map(r => `<tr>
                <td><strong>${r.strategy_name || '—'}</strong></td>
                <td>${r.buyer_id || '—'}</td>
                <td>$${(r.purchase_price || 0).toFixed(2)}</td>
                <td>$${(r.author_earnings || 0).toFixed(2)}</td>
                <td>$${(r.platform_fee || 0).toFixed(2)}</td>
                <td>${r.referrer_id ? '$' + (r.referral_earnings || 0).toFixed(2) : '—'}</td>
                <td>${r.created_at ? new Date(r.created_at).toLocaleDateString() : '—'}</td>
            </tr>`).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="7" class="table-empty">No revenue records yet</td></tr>';
        }
    } catch (e) {
        console.error('Revenue records error:', e);
    }
}

async function loadAuthorPayouts(authorId) {
    try {
        const payouts = await apiGet(`/api/v1/revenue/authors/${authorId}/payouts`);
        const tbody = document.getElementById('rev-payouts-tbody');
        if (payouts && payouts.length > 0) {
            tbody.innerHTML = payouts.map(p => `<tr>
                <td style="font-size:12px;">${p.payout_id || '—'}</td>
                <td><strong>$${(p.amount || 0).toFixed(2)}</strong></td>
                <td><span class="badge ${p.status === 'completed' ? 'badge-success' : p.status === 'pending' ? 'badge-warning' : 'badge'}">${p.status || '—'}</span></td>
                <td>${p.period_start ? new Date(p.period_start).toLocaleDateString() : '—'} - ${p.period_end ? new Date(p.period_end).toLocaleDateString() : '—'}</td>
                <td>${p.created_at ? new Date(p.created_at).toLocaleDateString() : '—'}</td>
                <td>${p.processed_at ? new Date(p.processed_at).toLocaleDateString() : '—'}</td>
            </tr>`).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="6" class="table-empty">No payouts yet</td></tr>';
        }
    } catch (e) {
        console.error('Revenue payouts error:', e);
    }
}

async function loadReferralData(referrerId) {
    try {
        // Get referral code
        const codeRes = await apiGet(`/api/v1/revenue/referrals/${referrerId}/code`);
        if (codeRes && codeRes.referral_code) {
            document.getElementById('rev-ref-code').textContent = codeRes.referral_code;
        }

        // Get referral stats
        const stats = await apiGet(`/api/v1/revenue/referrals/${referrerId}/stats`);
        if (stats) {
            document.getElementById('rev-ref-total').textContent = stats.total_referrals != null ? stats.total_referrals : '—';
            document.getElementById('rev-ref-earnings').textContent = stats.earnings != null ? '$' + stats.earnings.toFixed(2) : '—';
        }
    } catch (e) {
        console.error('Referral data error:', e);
    }
}

async function createReferralLink() {
    const userId = document.getElementById('user-id')?.textContent?.trim() || 'anonymous';
    try {
        const result = await apiPost('/api/v1/revenue/referrals/create', { referrer_id: userId });
        if (result && result.referral_code) {
            document.getElementById('rev-ref-code').textContent = result.referral_code;
            alert('Referral link created! Share your code: ' + result.referral_code);
        }
    } catch (e) {
        alert('Failed to create referral link: ' + (e.message || 'Unknown error'));
    }
}

function switchRevenueSection(section, btn) {
    // Update tab buttons
    document.querySelectorAll('#tab-marketplace .section-tab').forEach(t => t.classList.remove('active'));
    if (btn) btn.classList.add('active');

    // Toggle sections
    document.getElementById('rev-records-section').style.display = section === 'records' ? 'block' : 'none';
    document.getElementById('rev-payouts-section').style.display = section === 'payouts' ? 'block' : 'none';
    document.getElementById('rev-referrals-section').style.display = section === 'referrals' ? 'block' : 'none';
}

// ============================================================
// XAI (Explainable AI) Functions
// ============================================================

async function loadXaiData() {
    try {
        const [explainRes, featuresRes, statusRes] = await Promise.allSettled([
            apiGet('/api/v1/xai/explanations'),
            apiGet('/api/v1/xai/feature-importance'),
            apiGet('/api/v1/xai/status')
        ]);

        // Status
        if (statusRes.status === 'fulfilled' && statusRes.value) {
            const st = statusRes.value;
            document.getElementById('xai-status').textContent = st.status || 'active';
            document.getElementById('xai-count').textContent = st.total_explanations || '—';
        }

        // Explanations table
        const tbody = document.getElementById('xai-tbody');
        if (explainRes.status === 'fulfilled' && explainRes.value && explainRes.value.explanations) {
            const exps = explainRes.value.explanations;
            if (exps.length > 0) {
                document.getElementById('xai-top-factor').textContent = exps[0].top_factor || '—';
                document.getElementById('xai-avg-confidence').textContent = exps[0].confidence ? (exps[0].confidence * 100).toFixed(0) + '%' : '—';
                tbody.innerHTML = exps.map(e => `<tr>
                    <td>${e.symbol || '—'}</td>
                    <td><span class="signal-badge signal-${(e.signal || 'neutral').toLowerCase().replace(' ','-')}">${e.signal || '—'}</span></td>
                    <td>${e.confidence ? (e.confidence * 100).toFixed(1) + '%' : '—'}</td>
                    <td>${e.top_factor || '—'}</td>
                    <td>${e.top_contribution ? (e.top_contribution * 100).toFixed(1) + '%' : '—'}</td>
                    <td>${e.timeframe || '—'}</td>
                    <td>${e.timestamp || '—'}</td>
                </tr>`).join('');
            } else {
                tbody.innerHTML = '<tr><td colspan="7" class="table-empty">No explanations available yet</td></tr>';
            }
        } else {
            tbody.innerHTML = '<tr><td colspan="7" class="table-empty">Failed to load explanations</td></tr>';
        }

        // Feature importance table
        const featTbody = document.getElementById('xai-features-tbody');
        if (featuresRes.status === 'fulfilled' && featuresRes.value && featuresRes.value.features) {
            const feats = featuresRes.value.features;
            featTbody.innerHTML = feats.map(f => `<tr>
                <td>${f.name || '—'}</td>
                <td>${f.category || '—'}</td>
                <td>${f.importance ? (f.importance * 100).toFixed(1) + '%' : '—'}</td>
                <td>${f.description || '—'}</td>
            </tr>`).join('');
        } else {
            featTbody.innerHTML = '<tr><td colspan="4" class="table-empty">Failed to load feature importance</td></tr>';
        }
    } catch (e) {
        console.error('XAI data error:', e);
    }
}

async function explainSignal() {
    const symbol = document.getElementById('xai-symbol')?.value || 'BTCUSDT';
    const signal = document.getElementById('xai-signal')?.value || 'buy';
    const confidence = parseFloat(document.getElementById('xai-confidence')?.value || '0.85');
    const resultDiv = document.getElementById('xai-result');
    if (!resultDiv) return;
    resultDiv.innerHTML = '<p style="color:var(--text-muted);"><i class="fas fa-spinner fa-spin"></i> Generating explanation...</p>';
    try {
        const data = await apiPost('/api/v1/xai/explain-signal', { symbol, signal, confidence });
        if (data && data.explanation) {
            const exp = data.explanation;
            resultDiv.innerHTML = `<div style="background:var(--card-bg);border-radius:8px;padding:16px;border:1px solid var(--border);">
                <h4 style="margin-bottom:8px;">Explanation for ${exp.symbol || symbol}</h4>
                <p><strong>Signal:</strong> <span class="signal-badge signal-${(exp.signal || signal).toLowerCase().replace(' ','-')}">${exp.signal || signal}</span></p>
                <p><strong>Confidence:</strong> ${exp.confidence ? (exp.confidence * 100).toFixed(1) + '%' : '—'}</p>
                <p><strong>Top Factor:</strong> ${exp.top_factor || '—'} (${exp.top_contribution ? (exp.top_contribution * 100).toFixed(1) + '%' : '—'})</p>
                <p><strong>Reasoning:</strong> ${exp.reasoning || 'No reasoning available'}</p>
                ${exp.features && exp.features.length > 0 ? `
                <div style="margin-top:8px;">
                    <strong>Feature Contributions:</strong>
                    <div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(200px,1fr));gap:8px;margin-top:8px;">
                        ${exp.features.map(f => `<div style="background:var(--bg);padding:8px;border-radius:4px;font-size:13px;">
                            <span>${f.name}</span>
                            <div style="display:flex;align-items:center;gap:4px;margin-top:4px;">
                                <div style="flex:1;height:6px;background:var(--border);border-radius:3px;">
                                    <div style="width:${Math.min(Math.abs(f.contribution || 0) * 100, 100)}%;height:6px;background:${(f.contribution || 0) >= 0 ? 'var(--accent)' : 'var(--red)'};border-radius:3px;"></div>
                                </div>
                                <span style="font-size:11px;color:var(--text-muted);">${(f.contribution * 100).toFixed(1)}%</span>
                            </div>
                        </div>`).join('')}
                    </div>
                </div>` : ''}
            </div>`;
        } else {
            resultDiv.innerHTML = '<p style="color:var(--red);">Failed to generate explanation</p>';
        }
    } catch (e) {
        resultDiv.innerHTML = '<p style="color:var(--red);">Error: ' + (e.message || 'Unknown error') + '</p>';
    }
}

// ============================================================
// Market Scanner Functions
// ============================================================

async function loadScannerData() {
    try {
        const filter = document.getElementById('scanner-filter')?.value || 'all';
        const sort = document.getElementById('scanner-sort')?.value || 'opportunity';
        const [marketsRes, opportunitiesRes] = await Promise.allSettled([
            apiGet(`/api/v1/scanner/markets?type=${filter}&sort_by=${sort}`),
            apiGet('/api/v1/scanner/top-opportunities')
        ]);

        // Markets table
        const tbody = document.getElementById('scanner-tbody');
        if (marketsRes.status === 'fulfilled' && marketsRes.value && marketsRes.value.markets) {
            const markets = marketsRes.value.markets;
            tbody.innerHTML = markets.map(m => {
                const change = m.change_24h || 0;
                const opp = m.opportunity_score || 0;
                const signal = m.signal || 'neutral';
                const pattern = m.pattern || '—';
                return `<tr>
                    <td><strong>${m.symbol || '—'}</strong></td>
                    <td>$${m.price ? m.price.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2}) : '—'}</td>
                    <td style="color:${change >= 0 ? 'var(--accent)' : 'var(--red)'}">${change >= 0 ? '+' : ''}${change.toFixed(2)}%</td>
                    <td>${m.rsi ? m.rsi.toFixed(1) : '—'}</td>
                    <td>${m.macd ? m.macd.toFixed(2) : '—'}</td>
                    <td>${m.bb_width ? m.bb_width.toFixed(2) : '—'}</td>
                    <td>${m.volume ? (m.volume / 1000000).toFixed(1) + 'M' : '—'}</td>
                    <td>${m.volatility ? (m.volatility * 100).toFixed(1) + '%' : '—'}</td>
                    <td>${pattern !== '—' ? `<span class="signal-badge signal-${pattern.toLowerCase().includes('bull') ? 'buy' : pattern.toLowerCase().includes('bear') ? 'sell' : 'neutral'}">${pattern}</span>` : '—'}</td>
                    <td><div style="display:flex;align-items:center;gap:4px;"><div style="width:50px;height:6px;background:var(--border);border-radius:3px;"><div style="width:${opp * 10}%;height:6px;background:${opp >= 7 ? 'var(--accent)' : opp >= 4 ? 'var(--warning)' : 'var(--red)'};border-radius:3px;"></div></div><span style="font-size:12px;">${opp}/10</span></div></td>
                    <td><span class="signal-badge signal-${signal.toLowerCase().replace(' ','-')}">${signal}</span></td>
                </tr>`;
            }).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="11" class="table-empty">Failed to load scanner data</td></tr>';
        }

        // Top opportunities
        const oppDiv = document.getElementById('scanner-opportunities');
        if (opportunitiesRes.status === 'fulfilled' && opportunitiesRes.value && opportunitiesRes.value.opportunities) {
            const opps = opportunitiesRes.value.opportunities;
            oppDiv.innerHTML = opps.map(o => {
                const change = o.change_24h || 0;
                return `<div class="stat-card" style="cursor:pointer;" onclick="switchTab('chart')">
                    <h4>${o.symbol || '—'}</h4>
                    <p style="font-size:20px;font-weight:600;">$${o.price ? o.price.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2}) : '—'}</p>
                    <p style="color:${change >= 0 ? 'var(--accent)' : 'var(--red)'};font-size:14px;">${change >= 0 ? '+' : ''}${change.toFixed(2)}% (24h)</p>
                    <div style="margin-top:4px;display:flex;gap:8px;flex-wrap:wrap;">
                        <span class="signal-badge" style="background:${o.opportunity_score >= 7 ? 'var(--accent)' : o.opportunity_score >= 4 ? 'var(--warning)' : 'var(--red)'};color:#fff;">Score: ${o.opportunity_score}/10</span>
                        <span class="signal-badge signal-${(o.signal || 'neutral').toLowerCase()}">${o.signal || '—'}</span>
                    </div>
                    <p style="font-size:12px;color:var(--text-muted);margin-top:4px;">${o.reason || ''}</p>
                </div>`;
            }).join('');
        } else {
            oppDiv.innerHTML = '<p style="color:var(--text-muted);text-align:center;padding:20px;">No opportunities found</p>';
        }
    } catch (e) {
        console.error('Scanner data error:', e);
    }
}

// ============================================================
// Copy Trading Functions
// ============================================================

async function loadCopyTradingData() {
    try {
        const [providersRes, relationsRes, tradesRes, statusRes] = await Promise.allSettled([
            apiGet('/api/v1/copy-trading/providers'),
            apiGet('/api/v1/copy-trading/my-relations'),
            apiGet('/api/v1/copy-trading/my-trades'),
            apiGet('/api/v1/copy-trading/status')
        ]);

        // Status
        if (statusRes.status === 'fulfilled' && statusRes.value) {
            document.getElementById('ct-status').textContent = statusRes.value.status || 'active';
        }

        // Providers table
        const provTbody = document.getElementById('ct-providers-tbody');
        if (providersRes.status === 'fulfilled' && providersRes.value && providersRes.value.providers) {
            const providers = providersRes.value.providers;
            document.getElementById('ct-providers-count').textContent = providers.length;
            provTbody.innerHTML = providers.map(p => `<tr>
                <td><strong>${p.name || '—'}</strong></td>
                <td style="color:${(p.roi || 0) >= 0 ? 'var(--accent)' : 'var(--red)'}">${(p.roi || 0) >= 0 ? '+' : ''}${(p.roi || 0).toFixed(2)}%</td>
                <td>${p.win_rate ? (p.win_rate * 100).toFixed(0) + '%' : '—'}</td>
                <td>${p.total_trades || 0}</td>
                <td>${p.followers || 0}</td>
                <td><span class="signal-badge" style="background:${p.risk_level === 'conservative' ? 'var(--accent)' : p.risk_level === 'moderate' ? 'var(--warning)' : 'var(--red)'};color:#fff;">${p.risk_level || '—'}</span></td>
                <td>${p.min_copy_balance ? '$' + p.min_copy_balance.toLocaleString() : '—'}</td>
                <td><button class="btn btn-primary btn-sm" onclick="startCopying('${p.id}')"><i class="fas fa-copy"></i> Copy</button></td>
            </tr>`).join('');
        } else {
            provTbody.innerHTML = '<tr><td colspan="8" class="table-empty">Failed to load providers</td></tr>';
        }

        // Relations table
        const relTbody = document.getElementById('ct-relations-tbody');
        if (relationsRes.status === 'fulfilled' && relationsRes.value && relationsRes.value.relations) {
            const relations = relationsRes.value.relations;
            document.getElementById('ct-relations-count').textContent = relations.length;
            relTbody.innerHTML = relations.map(r => `<tr>
                <td>${r.provider_name || r.provider_id || '—'}</td>
                <td>${r.copy_mode || '—'}</td>
                <td>${r.risk_level || '—'}</td>
                <td>${r.max_allocation ? '$' + r.max_allocation.toLocaleString() : '—'}</td>
                <td>${r.active ? '<span style="color:var(--accent);">Yes</span>' : '<span style="color:var(--text-muted);">No</span>'}</td>
                <td>${r.created_at || '—'}</td>
                <td><button class="btn btn-sm btn-outline" style="color:var(--red);border-color:var(--red);" onclick="stopCopying('${r.id}')"><i class="fas fa-stop"></i> Stop</button></td>
            </tr>`).join('');
        } else {
            relTbody.innerHTML = '<tr><td colspan="7" class="table-empty">No active copy relations</td></tr>';
        }

        // Trades table
        const tradeTbody = document.getElementById('ct-trades-tbody');
        if (tradesRes.status === 'fulfilled' && tradesRes.value && tradesRes.value.trades) {
            const trades = tradesRes.value.trades;
            document.getElementById('ct-trades-count').textContent = trades.length;
            tradeTbody.innerHTML = trades.map(t => `<tr>
                <td>${t.provider_name || t.provider_id || '—'}</td>
                <td>${t.symbol || '—'}</td>
                <td><span class="signal-badge signal-${(t.side || 'buy').toLowerCase()}">${t.side || '—'}</span></td>
                <td>${t.quantity || '—'}</td>
                <td>${t.price ? '$' + t.price.toLocaleString(undefined,{minimumFractionDigits:2,maximumFractionDigits:2}) : '—'}</td>
                <td>${t.status || '—'}</td>
                <td>${t.timestamp || '—'}</td>
            </tr>`).join('');
        } else {
            tradeTbody.innerHTML = '<tr><td colspan="7" class="table-empty">No copied trades yet</td></tr>';
        }
    } catch (e) {
        console.error('Copy trading data error:', e);
    }
}

async function startCopying(providerId) {
    const mode = prompt('Copy mode (fixed_lot / proportional / ratio):', 'proportional');
    if (!mode) return;
    const risk = prompt('Risk level (conservative / moderate / aggressive):', 'moderate');
    if (!risk) return;
    const allocation = parseFloat(prompt('Max allocation ($):', '1000'));
    if (isNaN(allocation)) return;
    try {
        const result = await apiPost('/api/v1/copy-trading/start', {
            provider_id: providerId,
            copy_mode: mode,
            risk_level: risk,
            max_allocation: allocation
        });
        if (result && result.relation_id) {
            alert('Copy trading started! Relation ID: ' + result.relation_id);
            loadCopyTradingData();
        } else {
            alert('Failed to start copy trading');
        }
    } catch (e) {
        alert('Error: ' + (e.message || 'Unknown error'));
    }
}

async function stopCopying(relationId) {
    if (!confirm('Stop copying this provider?')) return;
    try {
        await apiPost('/api/v1/copy-trading/stop', { relation_id: relationId });
        alert('Copy trading stopped');
        loadCopyTradingData();
    } catch (e) {
        alert('Error: ' + (e.message || 'Unknown error'));
    }
}

// ============================================================
// Team Collaboration Functions
// ============================================================

async function loadTeamsData() {
    try {
        const [teamsRes, sessionsRes, statusRes] = await Promise.allSettled([
            apiGet('/api/v1/teams'),
            apiGet('/api/v1/teams/sessions'),
            apiGet('/api/v1/teams/status')
        ]);

        // Status
        if (statusRes.status === 'fulfilled' && statusRes.value) {
            document.getElementById('teams-status').textContent = statusRes.value.status || 'active';
        }

        // Teams table
        const tbody = document.getElementById('teams-tbody');
        if (teamsRes.status === 'fulfilled' && teamsRes.value && teamsRes.value.teams) {
            const teams = teamsRes.value.teams;
            document.getElementById('teams-count').textContent = teams.length;
            let totalMembers = 0;
            tbody.innerHTML = teams.map(t => {
                totalMembers += t.member_count || 0;
                return `<tr>
                    <td><strong>${t.name || '—'}</strong></td>
                    <td><span class="signal-badge" style="background:${t.plan === 'enterprise' ? 'var(--accent)' : t.plan === 'pro' ? 'var(--warning)' : 'var(--text-muted)'};color:#fff;">${t.plan || 'free'}</span></td>
                    <td>${t.member_count || 0}</td>
                    <td>${t.portfolio_count || 0}</td>
                    <td>${t.active_sessions || 0}</td>
                    <td>${t.created_at || '—'}</td>
                    <td><button class="btn btn-sm btn-outline" onclick="loadTeamMembers('${t.id}')"><i class="fas fa-users"></i> Members</button></td>
                </tr>`;
            }).join('');
            document.getElementById('teams-members-count').textContent = totalMembers;
        } else {
            tbody.innerHTML = '<tr><td colspan="7" class="table-empty">No teams found. Create your first team!</td></tr>';
        }

        // Sessions table
        const sessTbody = document.getElementById('teams-sessions-tbody');
        if (sessionsRes.status === 'fulfilled' && sessionsRes.value && sessionsRes.value.sessions) {
            const sessions = sessionsRes.value.sessions;
            document.getElementById('teams-sessions-count').textContent = sessions.length;
            sessTbody.innerHTML = sessions.map(s => `<tr>
                <td>${s.name || '—'}</td>
                <td>${s.team_name || s.team_id || '—'}</td>
                <td>${s.participant_count || 0}</td>
                <td><span style="color:${s.status === 'active' ? 'var(--accent)' : 'var(--text-muted)'};">${s.status || '—'}</span></td>
                <td>${s.created_at || '—'}</td>
                <td><button class="btn btn-sm btn-primary" onclick="joinSession('${s.id}')"><i class="fas fa-sign-in-alt"></i> Join</button></td>
            </tr>`).join('');
        } else {
            sessTbody.innerHTML = '<tr><td colspan="6" class="table-empty">No active sessions</td></tr>';
        }
    } catch (e) {
        console.error('Teams data error:', e);
    }
}

async function loadTeamMembers(teamId) {
    try {
        const data = await apiGet(`/api/v1/teams/${teamId}/members`);
        const tbody = document.getElementById('teams-members-tbody');
        if (data && data.members) {
            tbody.innerHTML = data.members.map(m => `<tr>
                <td>${m.username || m.user_id || '—'}</td>
                <td><span class="signal-badge" style="background:${m.role === 'owner' ? 'var(--accent)' : m.role === 'admin' ? 'var(--warning)' : 'var(--text-muted)'};color:#fff;">${m.role || '—'}</span></td>
                <td>${m.joined_at || '—'}</td>
                <td>${m.role !== 'owner' ? `<button class="btn btn-sm btn-outline" style="color:var(--red);border-color:var(--red);" onclick="removeTeamMember('${teamId}','${m.user_id}')"><i class="fas fa-times"></i></button>` : '—'}</td>
            </tr>`).join('');
        } else {
            tbody.innerHTML = '<tr><td colspan="4" class="table-empty">No members found</td></tr>';
        }
    } catch (e) {
        console.error('Team members error:', e);
    }
}

function showCreateTeamForm() {
    const name = prompt('Team name:', 'My Trading Team');
    if (!name) return;
    const plan = prompt('Plan (free / pro / enterprise):', 'free');
    if (!plan) return;
    createTeam(name, plan);
}

async function createTeam(name, plan) {
    try {
        const result = await apiPost('/api/v1/teams', { name, plan });
        const teamId = result?.team?.id || result?.team_id;
        if (result && teamId) {
            alert('Team created! ID: ' + teamId);
            loadTeamsData();
        } else {
            alert('Failed to create team');
        }
    } catch (e) {
        alert('Error: ' + (e.message || 'Unknown error'));
    }
}

async function removeTeamMember(teamId, userId) {
    if (!confirm('Remove this member?')) return;
    try {
        await apiDelete(`/api/v1/teams/${teamId}/members/${userId}`);
        alert('Member removed');
        loadTeamMembers(teamId);
    } catch (e) {
        alert('Error: ' + (e.message || 'Unknown error'));
    }
}
async function joinSession(sessionId) {
    try {
        const result = await apiPost(`/api/v1/sessions/${sessionId}/join`, {});
        if (result && (result.status === 'joined' || result.message === 'Joined session')) {
            alert('Joined session!');
            loadTeamsData();
        } else {
            alert('Failed to join session');
        }
    } catch (e) {
        alert('Error: ' + (e.message || 'Unknown error'));
    }
}

// ============================================================
// ORDERS FUNCTIONS
// ============================================================

async function loadOrdersData() {
    console.log('>>> loadOrdersData() START');
    try {
        console.log('>>> Fetching orders/open and orders/history...');
        const [openRes, historyRes] = await Promise.allSettled([
            apiGet('/api/v1/orders/open'),
            apiGet('/api/v1/orders/history')
        ]);
        console.log('>>> Orders results:',
            'open status:', openRes.status,
            'open value:', openRes.value,
            'history status:', historyRes.status,
            'history value:', historyRes.value);

        // Open orders
        const openTbody = document.getElementById('orders-tbody');
        if (openRes.status === 'fulfilled' && openRes.value && openRes.value.orders) {
            const orders = openRes.value.orders;
            if (orders.length === 0) {
                openTbody.innerHTML = '<tr><td colspan="9" class="table-empty">No open orders</td></tr>';
            } else {
                openTbody.innerHTML = orders.map(o => `
                    <tr>
                        <td>${o.symbol || '-'}</td>
                        <td><span class="badge ${o.side === 'buy' ? 'badge-buy' : 'badge-sell'}">${(o.side || '').toUpperCase()}</span></td>
                        <td>${o.type || '-'}</td>
                        <td>${o.quantity || o.qty || '-'}</td>
                        <td>${o.price ? '$' + parseFloat(o.price).toFixed(2) : 'Market'}</td>
                        <td>${o.filled || '0'}</td>
                        <td><span class="badge badge-warning">${o.status || 'UNKNOWN'}</span></td>
                        <td>${o.time ? new Date(o.time).toLocaleString() : '-'}</td>
                        <td><button class="btn btn-sm btn-danger" onclick="cancelOrder('${o.id}')"><i class="fas fa-times"></i> Cancel</button></td>
                    </tr>
                `).join('');
            }
        } else {
            openTbody.innerHTML = '<tr><td colspan="9" class="table-empty">Failed to load orders</td></tr>';
        }

        // Order history
        const historyTbody = document.getElementById('order-history-tbody');
        if (historyRes.status === 'fulfilled' && historyRes.value && historyRes.value.orders) {
            const history = historyRes.value.orders;
            if (history.length === 0) {
                historyTbody.innerHTML = '<tr><td colspan="8" class="table-empty">No order history</td></tr>';
            } else {
                historyTbody.innerHTML = history.map(o => `
                    <tr>
                        <td>${o.symbol || '-'}</td>
                        <td><span class="badge ${o.side === 'buy' ? 'badge-buy' : 'badge-sell'}">${(o.side || '').toUpperCase()}</span></td>
                        <td>${o.type || '-'}</td>
                        <td>${o.quantity || o.qty || '-'}</td>
                        <td>${o.price ? '$' + parseFloat(o.price).toFixed(2) : 'Market'}</td>
                        <td>${o.filled || '0'}</td>
                        <td><span class="badge ${o.status === 'filled' ? 'badge-success' : 'badge-secondary'}">${o.status || 'UNKNOWN'}</span></td>
                        <td>${o.time ? new Date(o.time).toLocaleString() : '-'}</td>
                    </tr>
                `).join('');
            }
        } else {
            historyTbody.innerHTML = '<tr><td colspan="8" class="table-empty">Failed to load order history</td></tr>';
        }
    } catch (e) {
        console.error('Failed to load orders:', e);
    }
}

async function placeOrder(event) {
    event.preventDefault();
    const symbol = document.getElementById('order-symbol').value;
    const side = document.getElementById('order-side').value;
    const type = document.getElementById('order-type').value;
    const quantity = document.getElementById('order-qty').value;
    const price = document.getElementById('order-price').value;
    const stopPrice = document.getElementById('order-stop').value;

    if (!symbol || !quantity) {
        alert('Please fill in symbol and quantity');
        return;
    }

    const payload = { symbol, side, type, quantity: parseFloat(quantity) };
    if (price && (type === 'limit' || type === 'stop_limit')) payload.price = parseFloat(price);
    if (stopPrice && (type === 'stop' || type === 'stop_limit')) payload.stop_price = parseFloat(stopPrice);

    try {
        const result = await apiPost('/api/v1/orders/place', payload);
        if (result && result.order) {
            alert('Order placed successfully!');
            document.getElementById('order-form').reset();
            loadOrdersData();
        } else {
            alert('Failed to place order: ' + (result.message || 'Unknown error'));
        }
    } catch (e) {
        alert('Error placing order: ' + (e.message || 'Unknown error'));
    }
}

async function cancelOrder(orderId) {
    if (!confirm('Are you sure you want to cancel this order?')) return;
    try {
        const result = await apiPost(`/api/v1/orders/${orderId}/cancel`, {});
        if (result && result.status === 'cancelled') {
            alert('Order cancelled');
            loadOrdersData();
        } else {
            alert('Failed to cancel order');
        }
    } catch (e) {
        alert('Error: ' + (e.message || 'Unknown error'));
    }
}

function switchTab(tabName) {
    try {
        console.log('=== switchTab() called ===', tabName);
        currentTab = tabName;

        // Hide all tab contents
        const allTabs = document.querySelectorAll('.tab-content');
        allTabs.forEach(t => {
            t.classList.remove('active');
            t.style.display = 'none';
        });

        // Reset all sidebar links
        document.querySelectorAll('.sidebar-link').forEach(l => l.classList.remove('active'));

        const tabEl = document.getElementById(`tab-${tabName}`);
        if (tabEl) {
            tabEl.classList.add('active');
            // Force visibility: direktly set display to override any CSS conflicts
            const displayVal = (tabName === 'chart') ? 'flex' : 'block';
            tabEl.style.display = displayVal;
        } else {
            console.warn('Tab element #tab-' + tabName + ' not found in DOM.');
            // Fallback to overview if tab not found to avoid black page
            if (tabName !== 'overview') return switchTab('overview');
            return;
        }

        const linkEl = document.querySelector(`.sidebar-link[data-tab="${tabName}"]`);
        if (linkEl) linkEl.classList.add('active');
        document.getElementById('dash-sidebar')?.classList.remove('open');

        // Execute data loading based on tab
        switch(tabName) {
            case 'markets': loadMarketsData(); break;
            case 'predictions': loadPredictions(); break;
            case 'model-perf': loadModelPerformance(); break;
            case 'whale': loadWhaleData(); break;
            case 'news': loadNewsData(); break;
            case 'sentiment': loadSentimentData(); break;
            case 'onchain': loadOnchainData(); break;
            case 'copilot': /* already loaded */ break;
            case 'health': checkPortfolioHealth(); break;
            case 'journal': loadJournalData(); break;
            case 'calendar': loadCalendarData(); break;
            case 'portfolio': loadPortfolioData(); break;
            case 'positions': loadPositionsData(); break;
            case 'risk': loadRiskData(); break;
            case 'watchlists': loadWatchlistsData(); break;
            case 'control': loadControlData(); break;
            case 'alerts': loadAlertsData(); break;
            case 'orders': loadOrdersData(); break;
            case 'webhooks': loadWebhooksData(); break;
            case 'billing': loadBillingData(); break;
            case 'public': loadPublicData(); break;
            case 'profile': loadProfile(); break;
            case 'exchanges': loadExchangeConnections(); break;
            case 'wallet': loadWallet(); break;
            case 'api': loadApiKeys(); break;
            case 'reports': /* static */ break;
            case 'marketplace': loadMarketplaceData(); loadRevenueData(); break;
            case 'community': /* static */ break;
            case 'notifications': loadNotifications(); break;
            case 'backtesting': /* static */ break;
            case 'strategies': loadStrategiesData(); break;
            case 'xai': loadXaiData(); break;
            case 'scanner': loadScannerData(); break;
            case 'copy-trading': loadCopyTradingData(); break;
            case 'teams': loadTeamsData(); break;
            case 'chart':
                setTimeout(initChart, 100);
                startPredictionPolling();
                break;
        }
    } catch (err) {
        console.error('CRITICAL: switchTab error:', err);
        showNotification('Failed to switch tab: ' + err.message, 'error');
    }
}

// ============================================================
// UTILITY FUNCTIONS
// ============================================================

function switchSectionTab(btn, sectionId) {
    const parent = btn.closest('.tab-content') || btn.parentElement;
    parent.querySelectorAll('.section-tab').forEach(t => t.classList.remove('active'));
    parent.querySelectorAll('.section-content').forEach(c => c.classList.remove('active'));
    btn.classList.add('active');
    const section = document.getElementById(sectionId);
    if (section) section.classList.add('active');
}

async function runBacktest() {
    const symbol = document.getElementById('bt-symbol')?.value || 'BTCUSDT';
    const strategy = document.getElementById('bt-strategy')?.value || 'momentum';
    const timeframe = document.getElementById('bt-timeframe')?.value || '1d';
    const start = document.getElementById('bt-start')?.value || '';
    const end = document.getElementById('bt-end')?.value || '';
    const capital = document.getElementById('bt-capital')?.value || 10000;
    const resultsDiv = document.getElementById('backtest-results');
    resultsDiv.classList.remove('hidden');

    // Show loading
    document.getElementById('bt-return').textContent = '...';
    document.getElementById('bt-sharpe').textContent = '...';
    document.getElementById('bt-maxdd').textContent = '...';
    document.getElementById('bt-winrate').textContent = '...';
    document.getElementById('bt-trades').textContent = '...';
    document.getElementById('bt-profit').textContent = '...';

    try {
        // Build payload matching BacktestRunRequest model
        const payload = {
            factor_name: strategy,
            symbol: symbol,
            start_date: start || '2024-01-01',
            end_date: end || new Date().toISOString().split('T')[0],
            config: {
                transaction_cost_pct: 0.001,
                slippage_pct: 0.001,
                min_trades: 10
            }
        };
        const data = await apiPost('/api/v1/backtest/run', payload);
        if (data && data.metrics) {
            const m = data.metrics;
            const fmtPct = (v) => v != null ? (v >= 0 ? '+' : '') + (v * 100).toFixed(2) + '%' : '--';
            const fmtNum = (v) => v != null ? v.toFixed(2) : '--';
            document.getElementById('bt-return').textContent = fmtPct(m.total_return);
            document.getElementById('bt-return').style.color = (m.total_return || 0) >= 0 ? 'var(--green)' : 'var(--red)';
            document.getElementById('bt-sharpe').textContent = fmtNum(m.sharpe_ratio);
            document.getElementById('bt-maxdd').textContent = m.max_drawdown != null ? (m.max_drawdown * 100).toFixed(2) + '%' : '--';
            document.getElementById('bt-maxdd').style.color = 'var(--red)';
            document.getElementById('bt-winrate').textContent = m.win_rate != null ? (m.win_rate * 100).toFixed(1) + '%' : '--';
            document.getElementById('bt-trades').textContent = m.total_trades || 0;
            document.getElementById('bt-profit').textContent = fmtNum(m.profit_factor);

            // Trade log (from equity_curve if available)
            const tbody = document.getElementById('bt-trade-log-body');
            if (tbody) {
                tbody.innerHTML = '<tr><td colspan="5" style="text-align:center;color:var(--text-muted);">Backtest completed. Result ID: ' + (data.result_id || 'N/A') + '</td></tr>';
            }

            // Benchmark comparison (from metrics)
            const setBench = (id, val, isPct) => {
                const el = document.getElementById(id);
                if (el) {
                    if (val != null) {
                        el.textContent = isPct ? ((val * 100).toFixed(2) + '%') : val.toFixed(2);
                        el.style.color = val >= 0 ? 'var(--green)' : 'var(--red)';
                    } else {
                        el.textContent = '--';
                    }
                }
            };
            setBench('bt-bench-bh', m.total_return, true);
            setBench('bt-bench-alpha', m.information_coefficient, false);
            setBench('bt-bench-beta', m.ic_ratio, false);
            setBench('bt-bench-ir', m.ic_ratio, false);
        }
    } catch (e) {
        console.warn('Backtest API unavailable:', e);
        document.getElementById('bt-return').textContent = 'N/A';
        document.getElementById('bt-sharpe').textContent = 'N/A';
        document.getElementById('bt-maxdd').textContent = 'N/A';
        document.getElementById('bt-winrate').textContent = 'N/A';
        document.getElementById('bt-trades').textContent = 'N/A';
        document.getElementById('bt-profit').textContent = 'N/A';
    }
}

function switchBacktestType(type, btn) {
    // Update active button
    document.querySelectorAll('.bt-type-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');

    // Show/hide forms
    document.getElementById('bt-form-standard').classList.toggle('hidden', type !== 'standard');
    document.getElementById('bt-form-walkforward').classList.toggle('hidden', type !== 'walkforward');
    document.getElementById('bt-form-montecarlo').classList.toggle('hidden', type !== 'montecarlo');

    // Show/hide results
    document.getElementById('backtest-results').classList.toggle('hidden', type !== 'standard');
    document.getElementById('walkforward-results').classList.toggle('hidden', type !== 'walkforward');
    document.getElementById('montecarlo-results').classList.toggle('hidden', type !== 'montecarlo');
}

async function runWalkForward(event) {
    event.preventDefault();
    const strategy = document.getElementById('wf-strategy')?.value || 'momentum';
    const symbol = document.getElementById('wf-symbol')?.value || 'BTC/USDT';
    const timeframe = document.getElementById('wf-timeframe')?.value || '1d';
    const trainSize = document.getElementById('wf-train')?.value || 60;
    const testSize = document.getElementById('wf-test')?.value || 30;
    const capital = document.getElementById('wf-capital')?.value || 10000;

    const resultsDiv = document.getElementById('walkforward-results');
    resultsDiv.classList.remove('hidden');

    document.getElementById('wf-avg-return').textContent = '...';
    document.getElementById('wf-avg-sharpe').textContent = '...';
    document.getElementById('wf-avg-maxdd').textContent = '...';
    document.getElementById('wf-robustness').textContent = '...';
    document.getElementById('wf-windows').textContent = '...';
    document.getElementById('wf-avg-trades').textContent = '...';

    try {
        // Build payload matching WalkForwardRequest model
        const payload = {
            factor_name: strategy,
            symbol: symbol,
            start_date: '2024-01-01',
            end_date: new Date().toISOString().split('T')[0],
            n_splits: parseInt(trainSize) || 4,
            config: {
                transaction_cost_pct: 0.001,
                slippage_pct: 0.001,
                min_trades: 10
            }
        };
        const data = await apiPost('/api/v1/backtest/walk-forward', payload);
        if (data) {
            const fmtPct = (v) => v != null ? (v >= 0 ? '+' : '') + (v * 100).toFixed(2) + '%' : '--';
            document.getElementById('wf-avg-return').textContent = data.metrics ? fmtPct(data.metrics.total_return) : '--';
            document.getElementById('wf-avg-sharpe').textContent = data.metrics ? data.metrics.sharpe_ratio.toFixed(2) : '--';
            document.getElementById('wf-avg-maxdd').textContent = data.metrics ? (data.metrics.max_drawdown * 100).toFixed(2) + '%' : '--';
            document.getElementById('wf-robustness').textContent = data.splits ? (data.splits.length > 0 ? 'OK' : 'N/A') : '--';
            document.getElementById('wf-windows').textContent = data.splits ? data.splits.length : 0;
            document.getElementById('wf-avg-trades').textContent = data.metrics ? data.metrics.total_trades : 0;

            const tbody = document.getElementById('wf-windows-body');
            if (tbody && data.splits) {
                tbody.innerHTML = data.splits.map((w, i) => `
                    <tr>
                        <td>Window ${i + 1}</td>
                        <td style="color:${(w.metrics.total_return || 0) >= 0 ? 'var(--green)' : 'var(--red)'}">${fmtPct(w.metrics.total_return)}</td>
                        <td style="color:${(w.metrics.total_return || 0) >= 0 ? 'var(--green)' : 'var(--red)'}">${fmtPct(w.metrics.total_return)}</td>
                        <td>${w.metrics.sharpe_ratio != null ? w.metrics.sharpe_ratio.toFixed(2) : '--'}</td>
                        <td>${w.metrics.sharpe_ratio != null ? w.metrics.sharpe_ratio.toFixed(2) : '--'}</td>
                        <td>${w.metrics.total_trades || 0}</td>
                    </tr>
                `).join('');
            }
        }
    } catch (e) {
        console.warn('Walk forward API unavailable:', e);
        document.getElementById('wf-avg-return').textContent = 'N/A';
        document.getElementById('wf-avg-sharpe').textContent = 'N/A';
        document.getElementById('wf-avg-maxdd').textContent = 'N/A';
        document.getElementById('wf-robustness').textContent = 'N/A';
        document.getElementById('wf-windows').textContent = 'N/A';
        document.getElementById('wf-avg-trades').textContent = 'N/A';
    }
}

async function runMonteCarlo(event) {
        event.preventDefault();
        const strategy = document.getElementById('mc-strategy')?.value || 'momentum';
        const symbol = document.getElementById('mc-symbol')?.value || 'BTC/USDT';
        const runs = parseInt(document.getElementById('mc-runs')?.value) || 100;
        const timeframe = document.getElementById('mc-timeframe')?.value || '1d';
        const period = parseInt(document.getElementById('mc-period')?.value) || 30;
        const capital = parseFloat(document.getElementById('mc-capital')?.value) || 10000;
    
        const resultsDiv = document.getElementById('montecarlo-results');
        resultsDiv.classList.remove('hidden');
    
        document.getElementById('mc-exp-return').textContent = '...';
        document.getElementById('mc-var95').textContent = '...';
        document.getElementById('mc-var99').textContent = '...';
        document.getElementById('mc-max-return').textContent = '...';
        document.getElementById('mc-min-return').textContent = '...';
        document.getElementById('mc-profit-prob').textContent = '...';
    
        try {
            const payload = {
                symbol: symbol,
                strategy: strategy,
                num_simulations: runs,
                forecast_days: period,
                initial_capital: capital,
                config: {
                    transaction_cost_pct: 0.001,
                    slippage_pct: 0.001
                }
            };
            const data = await apiPost('/api/v1/backtest/monte-carlo', payload);
            if (data) {
                const fmtPct = (v) => v != null ? (v >= 0 ? '+' : '') + (v * 100).toFixed(2) + '%' : '--';
                document.getElementById('mc-exp-return').textContent = fmtPct(data.expected_return);
                document.getElementById('mc-var95').textContent = data.var_95 != null ? (data.var_95 * 100).toFixed(2) + '%' : '--';
                document.getElementById('mc-var95').style.color = 'var(--red)';
                document.getElementById('mc-var99').textContent = data.var_99 != null ? (data.var_99 * 100).toFixed(2) + '%' : '--';
                document.getElementById('mc-var99').style.color = 'var(--red)';
                document.getElementById('mc-max-return').textContent = fmtPct(data.max_return);
                document.getElementById('mc-max-return').style.color = 'var(--green)';
                document.getElementById('mc-min-return').textContent = fmtPct(data.min_return);
                document.getElementById('mc-min-return').style.color = 'var(--red)';
                document.getElementById('mc-profit-prob').textContent = data.profit_probability != null ? (data.profit_probability * 100).toFixed(1) + '%' : '--';
    
                // Percentiles table
                const tbody = document.getElementById('mc-percentiles-body');
                if (tbody && data.percentiles) {
                    const p = data.percentiles;
                    tbody.innerHTML = `<tr>
                        <td>Return</td>
                        <td>${fmtPct(p.p5)}</td>
                        <td>${fmtPct(p.p25)}</td>
                        <td>${fmtPct(p.p50)}</td>
                        <td>${fmtPct(p.p75)}</td>
                        <td>${fmtPct(p.p95)}</td>
                    </tr>`;
                }
            }
        } catch (e) {
            console.warn('Monte Carlo API unavailable:', e);
            document.getElementById('mc-exp-return').textContent = 'N/A';
            document.getElementById('mc-var95').textContent = 'N/A';
            document.getElementById('mc-var99').textContent = 'N/A';
            document.getElementById('mc-max-return').textContent = 'N/A';
            document.getElementById('mc-min-return').textContent = 'N/A';
            document.getElementById('mc-profit-prob').textContent = 'N/A';
        }
    }

function exportBacktestResults() {
    const table = document.getElementById('bt-trade-log-table');
    if (table) {
        exportTableToCSV('bt-trade-log-table', 'backtest_trades.csv');
    } else {
        showNotification('No backtest results to export', 'warning');
    }
}

/* ===== Reports Functions ===== */
let currentReportPeriod = 'daily';
let currentReportData = null;

function switchReportPeriod(period, btn) {
    currentReportPeriod = period;
    document.querySelectorAll('.report-period-btn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
}

async function generateReport(type, format) {
    const previewDiv = document.getElementById('report-preview');
    const contentDiv = document.getElementById('report-preview-content');
    previewDiv.classList.remove('hidden');
    contentDiv.innerHTML = '<p style="color:var(--text-muted);text-align:center;padding:40px;"><i class="fas fa-spinner fa-spin"></i> Generating report...</p>';

    try {
        const params = new URLSearchParams({
            type: type,
            period: currentReportPeriod,
            format: format || 'preview'
        });
        const data = await apiGet(`/api/v1/reports/generate?${params.toString()}`);

        if (data) {
            currentReportData = data;
            if (format === 'pdf' || format === 'excel' || format === 'csv') {
                // Trigger file download
                downloadReport(format);
                previewDiv.classList.add('hidden');
                showNotification(`${type} report downloaded as ${format.toUpperCase()}`, 'success');
                return;
            }

            // Render preview
            let html = '';
            if (data.summary) {
                html += '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:12px;margin-bottom:16px;">';
                for (const [key, val] of Object.entries(data.summary)) {
                    const label = key.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
                    const isNum = typeof val === 'number';
                    html += `<div style="background:var(--bg-secondary);border-radius:8px;padding:12px;text-align:center;">
                        <div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;letter-spacing:0.5px;margin-bottom:4px;">${label}</div>
                        <div style="font-size:18px;font-weight:700;color:var(--text-primary);font-family:var(--font-mono);">${isNum ? (val >= 0 ? '+' : '') + (val * 100).toFixed(2) + '%' : val}</div>
                    </div>`;
                }
                html += '</div>';
            }
            if (data.table && data.table.length > 0) {
                const headers = Object.keys(data.table[0]);
                html += '<div class="table-container" style="max-height:300px;overflow-y:auto;"><table class="data-table"><thead><tr>' +
                    headers.map(h => `<th>${h.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())}</th>`).join('') +
                    '</tr></thead><tbody>' +
                    data.table.map(row => '<tr>' + headers.map(h => {
                        const val = row[h];
                        const isNum = typeof val === 'number';
                        return `<td style="${isNum ? (val >= 0 ? 'color:var(--green)' : 'color:var(--red)') : ''}">${isNum ? (val * 100).toFixed(2) + '%' : (val != null ? val : '--')}</td>`;
                    }).join('') + '</tr>').join('') +
                    '</tbody></table></div>';
            }
            if (data.text) {
                html += `<div style="background:var(--bg-secondary);border-radius:8px;padding:16px;font-size:13px;line-height:1.6;color:var(--text-secondary);white-space:pre-wrap;">${data.text}</div>`;
            }
            if (!html) {
                html = '<p style="color:var(--text-muted);text-align:center;padding:40px;">Report generated successfully. Use Download buttons to export.</p>';
            }
            contentDiv.innerHTML = html;
            showNotification(`${type} report generated`, 'success');
        }
    } catch (e) {
        console.warn('Report generation API unavailable:', e);
        contentDiv.innerHTML = '<p style="color:var(--text-muted);text-align:center;padding:40px;">Report generation unavailable. Showing demo data.</p>' +
            '<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(160px,1fr));gap:12px;margin-bottom:16px;">' +
            '<div style="background:var(--bg-secondary);border-radius:8px;padding:12px;text-align:center;"><div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;">Total P&L</div><div style="font-size:18px;font-weight:700;color:var(--green);font-family:var(--font-mono);">+12.45%</div></div>' +
            '<div style="background:var(--bg-secondary);border-radius:8px;padding:12px;text-align:center;"><div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;">Win Rate</div><div style="font-size:18px;font-weight:700;color:var(--text-primary);font-family:var(--font-mono);">68.3%</div></div>' +
            '<div style="background:var(--bg-secondary);border-radius:8px;padding:12px;text-align:center;"><div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;">Sharpe</div><div style="font-size:18px;font-weight:700;color:var(--text-primary);font-family:var(--font-mono);">1.87</div></div>' +
            '<div style="background:var(--bg-secondary);border-radius:8px;padding:12px;text-align:center;"><div style="font-size:10px;color:var(--text-muted);text-transform:uppercase;">Max DD</div><div style="font-size:18px;font-weight:700;color:var(--red);font-family:var(--font-mono);">-8.21%</div></div>' +
            '</div>';
    }
}

function downloadReport(format) {
    if (!currentReportData) {
        showNotification('No report data to download. Generate a report first.', 'warning');
        return;
    }

    try {
        let content = '';
        let filename = `report_${currentReportPeriod}_${Date.now()}`;
        let mimeType = 'text/plain';

        if (format === 'csv') {
            // Generate CSV from table data
            if (currentReportData.table && currentReportData.table.length > 0) {
                const headers = Object.keys(currentReportData.table[0]);
                content = headers.join(',') + '\n';
                content += currentReportData.table.map(row =>
                    headers.map(h => {
                        const val = row[h];
                        return val != null ? val : '';
                    }).join(',')
                ).join('\n');
            } else if (currentReportData.summary) {
                content = 'Metric,Value\n';
                for (const [key, val] of Object.entries(currentReportData.summary)) {
                    content += `${key},${val}\n`;
                }
            }
            filename += '.csv';
            mimeType = 'text/csv';
        } else if (format === 'pdf') {
            // Generate simple HTML-based PDF content
            content = generateReportHTML();
            filename += '.html';
            mimeType = 'text/html';
        } else if (format === 'excel') {
            // Generate CSV as simple Excel substitute
            if (currentReportData.table && currentReportData.table.length > 0) {
                const headers = Object.keys(currentReportData.table[0]);
                content = headers.join('\t') + '\n';
                content += currentReportData.table.map(row =>
                    headers.map(h => row[h] != null ? row[h] : '').join('\t')
                ).join('\n');
            }
            filename += '.xls';
            mimeType = 'application/vnd.ms-excel';
        }

        // Trigger download
        const blob = new Blob([content], { type: mimeType });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = filename;
        document.body.appendChild(a);
        a.click();
        document.body.removeChild(a);
        URL.revokeObjectURL(url);
        showNotification(`Report downloaded as ${filename}`, 'success');
    } catch (e) {
        console.warn('Download failed:', e);
        showNotification('Failed to download report', 'error');
    }
}

function generateReportHTML() {
    const reportName = `Report - ${currentReportPeriod.charAt(0).toUpperCase() + currentReportPeriod.slice(1)}`;
    let html = `<!DOCTYPE html><html><head><meta charset="UTF-8"><title>${reportName}</title>`;
    html += '<style>body{font-family:Arial,sans-serif;padding:40px;color:#333;}h1{color:#0a0e17;}table{width:100%;border-collapse:collapse;margin-top:16px;}th,td{padding:10px 12px;text-align:left;border-bottom:1px solid #e0e0e0;}th{background:#f5f5f5;font-weight:600;}.metric{display:inline-block;padding:16px;margin:8px;background:#f9f9f9;border-radius:8px;text-align:center;min-width:140px;}.metric-label{font-size:11px;text-transform:uppercase;color:#888;}.metric-value{font-size:22px;font-weight:700;margin-top:4px;}.positive{color:#00c853;}.negative{color:#ff1744;}</style></head><body>';
    html += `<h1>${reportName}</h1><p>Generated: ${new Date().toLocaleString()}</p>`;

    if (currentReportData.summary) {
        html += '<div style="display:flex;flex-wrap:wrap;gap:8px;margin:20px 0;">';
        for (const [key, val] of Object.entries(currentReportData.summary)) {
            const label = key.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase());
            const isNum = typeof val === 'number';
            const cls = isNum ? (val >= 0 ? 'positive' : 'negative') : '';
            html += `<div class="metric"><div class="metric-label">${label}</div><div class="metric-value ${cls}">${isNum ? (val >= 0 ? '+' : '') + (val * 100).toFixed(2) + '%' : val}</div></div>`;
        }
        html += '</div>';
    }

    if (currentReportData.table && currentReportData.table.length > 0) {
        const headers = Object.keys(currentReportData.table[0]);
        html += '<table><thead><tr>' + headers.map(h => `<th>${h.replace(/_/g, ' ').replace(/\b\w/g, c => c.toUpperCase())}</th>`).join('') + '</tr></thead><tbody>';
        html += currentReportData.table.map(row => '<tr>' + headers.map(h => {
            const val = row[h];
            const isNum = typeof val === 'number';
            const cls = isNum ? (val >= 0 ? 'positive' : 'negative') : '';
            return `<td class="${cls}">${isNum ? (val * 100).toFixed(2) + '%' : (val != null ? val : '--')}</td>`;
        }).join('') + '</tr>').join('');
        html += '</tbody></table>';
    }

    html += '</body></html>';
    return html;
}

/* ===== Community Functions ===== */
function switchCommunitySection(section, btn) {
    document.querySelectorAll('#tab-community .section-tab').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');

    document.getElementById('community-chat-section').classList.toggle('hidden', section !== 'chat');
    document.getElementById('community-leaderboard-section').classList.toggle('hidden', section !== 'leaderboard');
    document.getElementById('community-signals-section').classList.toggle('hidden', section !== 'signals');
    document.getElementById('community-discussions-section').classList.toggle('hidden', section !== 'discussions');
}

function switchCommunityChannel(channel, el) {
    document.querySelectorAll('.community-channel').forEach(c => c.classList.remove('active'));
    if (el) {
        el.classList.add('active');
    } else {
        // Fallback: find the element by its onclick attribute
        document.querySelectorAll('.community-channel').forEach(c => {
            if (c.getAttribute('onclick') && c.getAttribute('onclick').includes(`'${channel}'`)) {
                c.classList.add('active');
            }
        });
    }
    // Load channel messages
    loadChannelMessages(channel);
}

async function loadChannelMessages(channel) {
    const container = document.getElementById('community-messages');
    try {
        const data = await apiGet(`/api/v1/community/messages?channel=${channel}`);
        if (data && data.messages) {
            container.innerHTML = data.messages.map(m => `
                <div class="community-msg">
                    <div class="msg-header"><strong>${m.author}</strong><span class="msg-time">${m.time}</span></div>
                    <p>${m.text}</p>
                </div>
            `).join('');
        }
    } catch (e) {
        console.warn('Community messages API unavailable:', e);
        // Keep existing demo messages
    }
}

async function sendCommunityMessage() {
    const input = document.getElementById('community-input-field');
    const text = input.value.trim();
    if (!text) return;

    const container = document.getElementById('community-messages');
    container.innerHTML += `
        <div class="community-msg">
            <div class="msg-header"><strong>You</strong><span class="msg-time">Just now</span></div>
            <p>${text}</p>
        </div>
    `;
    input.value = '';
    container.scrollTop = container.scrollHeight;

    try {
        await apiPost('/api/v1/community/messages', { text: text, channel: 'general' });
    } catch (e) {
        console.warn('Send message API unavailable:', e);
    }
}

function switchLeaderboardMetric(metric, btn) {
    document.querySelectorAll('#community-leaderboard-section .btn').forEach(b => {
        b.classList.remove('btn-primary');
        b.classList.add('btn-outline');
    });
    btn.classList.remove('btn-outline');
    btn.classList.add('btn-primary');

    // Sort leaderboard rows by selected metric
    const tbody = document.getElementById('leaderboard-body');
    const rows = Array.from(tbody.querySelectorAll('tr'));
    const metricIdx = { pnl: 2, winrate: 3, sharpe: 4, trades: 5 }[metric] || 2;

    rows.sort((a, b) => {
        const aVal = parseFloat(a.cells[metricIdx]?.textContent?.replace(/[+%]/g, '') || '0');
        const bVal = parseFloat(b.cells[metricIdx]?.textContent?.replace(/[+%]/g, '') || '0');
        return bVal - aVal;
    });

    rows.forEach((row, i) => {
        row.cells[0].textContent = i + 1;
        tbody.appendChild(row);
    });
}

async function loadSharedSignals() {
    const strategy = document.getElementById('signal-filter-strategy')?.value || 'all';
    const symbol = document.getElementById('signal-filter-symbol')?.value || 'all';
    const container = document.getElementById('shared-signals-list');

    try {
        const params = new URLSearchParams();
        if (strategy !== 'all') params.set('strategy', strategy);
        if (symbol !== 'all') params.set('symbol', symbol);
        const data = await apiGet(`/api/v1/community/signals?${params.toString()}`);
        if (data && data.signals) {
            container.innerHTML = data.signals.map(s => `
                <div class="community-card" style="margin-bottom:10px;">
                    <div class="community-avatar" style="background:${s.avatar_color || '#818cf8'};">${s.initials}</div>
                    <div class="community-body">
                        <div style="display:flex;justify-content:space-between;align-items:center;">
                            <h4>${s.author} <span class="badge badge-success" style="font-size:10px;">${s.strategy}</span></h4>
                            <span style="font-size:11px;color:var(--text-muted);">${s.time}</span>
                        </div>
                        <p><strong>Signal:</strong> ${s.direction} ${s.symbol} @ $${s.price} — Target: $${s.target}, Stop: $${s.stop}</p>
                        <div class="community-meta">
                            <span><i class="fas fa-arrow-up" style="color:var(--green);"></i> +${s.expected_return}% expected</span>
                            <span><i class="fas fa-chart-line"></i> Confidence: ${s.confidence}%</span>
                            <span><i class="fas fa-thumbs-up"></i> ${s.upvotes}</span>
                            <span><i class="fas fa-copy"></i> ${s.copies} copies</span>
                        </div>
                        <div style="margin-top:8px;display:flex;gap:6px;">
                            <button class="btn btn-xs btn-outline" onclick="upvoteSignal(${s.id})"><i class="fas fa-thumbs-up"></i> Upvote</button>
                            <button class="btn btn-xs btn-primary" onclick="copySignal(${s.id})"><i class="fas fa-copy"></i> Copy Signal</button>
                        </div>
                    </div>
                </div>
            `).join('');
        }
    } catch (e) {
        console.warn('Shared signals API unavailable:', e);
    }
}

function upvoteSignal(signalId) {
    showNotification('Signal upvoted!', 'success');
}

function copySignal(signalId) {
    showNotification('Signal copied to your trading queue!', 'success');
}

function shareSignal() {
    showNotification('Signal sharing dialog opened', 'info');
}

function switchDiscussionFilter(filter, btn) {
    document.querySelectorAll('#community-discussions-section .btn').forEach(b => {
        b.classList.remove('btn-primary');
        b.classList.add('btn-outline');
    });
    btn.classList.remove('btn-outline');
    btn.classList.add('btn-primary');
}

function showNewDiscussionForm() {
    showNotification('New discussion form opened', 'info');
}

function openDiscussion(discussionId) {
    showNotification(`Opening discussion #${discussionId}`, 'info');
}

/* ===== Settings Functions ===== */
function switchSettingsSection(section, btn) {
    document.querySelectorAll('#tab-profile .section-tab').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');

    document.getElementById('settings-profile-section').classList.toggle('hidden', section !== 'profile');
    document.getElementById('settings-security-section').classList.toggle('hidden', section !== 'security');
    document.getElementById('settings-notifications-section').classList.toggle('hidden', section !== 'notifications');
    document.getElementById('settings-preferences-section').classList.toggle('hidden', section !== 'preferences');
    document.getElementById('settings-apikeys-section').classList.toggle('hidden', section !== 'api-keys');
}

/* 2FA Functions */
async function enable2FA() {
    try {
        var setupResponse = await apiPost('/api/v1/auth/2fa/setup', {});
        if (!setupResponse) throw new Error('Failed to initiate 2FA setup');

        var qrContainer = document.getElementById('2fa-qr-placeholder');
        if (qrContainer) {
            var qrUrl = 'https://chart.googleapis.com/chart?chs=200x200&cht=qr&chl=' + encodeURIComponent(setupResponse.qr_code_uri) + '&choe=UTF-8';
            qrContainer.innerHTML = '<img src="' + qrUrl + '" alt="QR Code" style="width:180px;height:180px;border-radius:4px;">';
        }

        window._2faBackupCodes = setupResponse.backup_codes;

        var backupHtml = '<div style="margin-top:8px;font-size:12px;color:var(--text-muted);">' +
            '<strong style="color:var(--warning);">&#9888; Save these backup codes!</strong> ' +
            'Each code can be used only once if you lose access to your authenticator app.<br>' +
            '<code style="display:inline-block;background:var(--bg-primary);padding:8px;border-radius:4px;margin-top:4px;font-size:13px;letter-spacing:1px;">' +
            setupResponse.backup_codes.join('  ') +
            '</code></div>';

        document.getElementById('2fa-setup-area').classList.remove('hidden');
        document.getElementById('2fa-enable-btn').classList.add('hidden');

        var existingBackup = document.getElementById('2fa-backup-codes-display');
        if (!existingBackup) {
            var backupDiv = document.createElement('div');
            backupDiv.id = '2fa-backup-codes-display';
            backupDiv.innerHTML = backupHtml;
            document.getElementById('2fa-setup-area').appendChild(backupDiv);
        }

        showNotification('Scan the QR code with your authenticator app', 'info');
    } catch (e) {
        showNotification('Failed to setup 2FA: ' + e.message, 'error');
    }
}

async function verify2FA() {
    var code = document.getElementById('2fa-code').value.trim();
    if (!code || code.length < 6) {
        showNotification('Please enter a valid 6-digit code', 'warning');
        return;
    }

    try {
        var verifyResponse = await apiPost('/api/v1/auth/2fa/verify', { code: code });
        if (!verifyResponse) throw new Error('Verification failed');

        var enableResponse = await apiPost('/api/v1/auth/2fa/enable', { code: code });
        if (!enableResponse) throw new Error('Failed to enable 2FA');

        document.getElementById('2fa-badge').textContent = 'Enabled';
        document.getElementById('2fa-badge').className = 'badge badge-success';
        document.getElementById('2fa-setup-area').classList.add('hidden');
        document.getElementById('2fa-disable-btn').classList.remove('hidden');
        document.getElementById('2fa-code').value = '';

        var backupDisplay = document.getElementById('2fa-backup-codes-display');
        if (backupDisplay) backupDisplay.remove();

        showNotification('2FA has been enabled successfully!', 'success');
    } catch (e) {
        showNotification('Failed to enable 2FA: ' + e.message, 'error');
    }
}

async function disable2FA() {
    var password = prompt('Enter your password to disable 2FA:');
    if (!password) return;

    var code = prompt('Enter your current 2FA code or a backup code:');
    if (!code) return;

    try {
        var response = await apiPost('/api/v1/auth/2fa/disable', {
            code: code,
            password: password
        });
        if (!response) throw new Error('Failed to disable 2FA');

        document.getElementById('2fa-badge').textContent = 'Disabled';
        document.getElementById('2fa-badge').className = 'badge badge-secondary';
        document.getElementById('2fa-disable-btn').classList.add('hidden');
        document.getElementById('2fa-enable-btn').classList.remove('hidden');
        showNotification('2FA has been disabled', 'info');
    } catch (e) {
        showNotification('Failed to disable 2FA: ' + e.message, 'error');
    }
}

async function handle2FALogin() {
    var code = document.getElementById('2fa-login-code').value.trim();
    if (!code || code.length < 6) {
        showNotification('Please enter a valid 6-digit code', 'warning');
        return;
    }

    var btn = document.getElementById('2fa-login-btn');
    var originalText = btn.innerHTML;
    btn.innerHTML = '<span class="btn-loader" style="display:inline-block"></span>';
    btn.disabled = true;

    try {
        var response = await fetch('/api/v1/auth/2fa/login', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                temp_token: window._2faTempToken,
                code: code
            })
        });
        if (!response.ok) {
            var errData = await response.json();
            throw new Error(errData.detail || 'Invalid 2FA code');
        }
        var data = await response.json();

        accessToken = data.access_token;
        refreshToken = data.refresh_token;
        localStorage.setItem('accessToken', data.access_token);
        localStorage.setItem('refreshToken', data.refresh_token);
        window._2faTempToken = null;

        document.getElementById('login-overlay').classList.add('hidden');
        showDashboard();
        loadAllStatuses();
        loadProfile();
        connectWebSocket();
    } catch (e) {
        showNotification(e.message, 'error');
    } finally {
        btn.innerHTML = originalText;
        btn.disabled = false;
    }
}

async function load2FAStatus() {
    try {
        var status = await apiGet('/api/v1/auth/2fa/status');
        if (status) {
            if (status.enabled) {
                document.getElementById('2fa-badge').textContent = 'Enabled';
                document.getElementById('2fa-badge').className = 'badge badge-success';
                document.getElementById('2fa-disable-btn').classList.remove('hidden');
                document.getElementById('2fa-enable-btn').classList.add('hidden');
            } else {
                document.getElementById('2fa-badge').textContent = 'Disabled';
                document.getElementById('2fa-badge').className = 'badge badge-secondary';
                document.getElementById('2fa-disable-btn').classList.add('hidden');
                document.getElementById('2fa-enable-btn').classList.remove('hidden');
            }
        }
    } catch (e) {
        console.error('Failed to load 2FA status:', e);
    }
}

/* Notification Settings */
async function saveNotificationSettings() {
    try {
        const payload = {
            email_trade: document.getElementById('notif-email-trade')?.checked || false,
            email_daily: document.getElementById('notif-email-daily')?.checked || false,
            email_risk: document.getElementById('notif-email-risk')?.checked || false,
            email_news: document.getElementById('notif-email-news')?.checked || false,
            email_billing: document.getElementById('notif-email-billing')?.checked || false,
            push_trade: document.getElementById('notif-push-trade')?.checked || false,
            push_signal: document.getElementById('notif-push-signal')?.checked || false,
            push_risk: document.getElementById('notif-push-risk')?.checked || false,
            push_price: document.getElementById('notif-push-price')?.checked || false,
            sms_risk: document.getElementById('notif-sms-risk')?.checked || false,
            sms_2fa: document.getElementById('notif-sms-2fa')?.checked || false,
            sms_withdrawal: document.getElementById('notif-sms-withdrawal')?.checked || false,
            phone: document.getElementById('notif-phone')?.value || '',
            sound_trade: document.getElementById('notif-sound-trade')?.checked || false,
            sound_signal: document.getElementById('notif-sound-signal')?.checked || false,
            sound_risk: document.getElementById('notif-sound-risk')?.checked || false,
            sound_error: document.getElementById('notif-sound-error')?.checked || false,
        };
        await apiPut('/api/v1/auth/settings', { notifications: payload });
        showNotification('Notification settings saved successfully!', 'success');
    } catch (e) {
        showNotification('Failed to save notification settings', 'error');
    }
}

/* Preferences */
async function savePreferences() {
    try {
        const payload = {
            theme: document.getElementById('set-theme')?.value || 'dark',
            compact_mode: document.getElementById('set-compact')?.checked || false,
            language: document.getElementById('set-language')?.value || 'en',
            number_format: document.getElementById('set-number-format')?.value || 'en-US',
            currency: document.getElementById('set-currency')?.value || 'USD',
            chart_interval: document.getElementById('set-chart-interval')?.value || '1d',
            indicators: {
                sma: document.getElementById('set-ind-sma')?.checked || false,
                ema: document.getElementById('set-ind-ema')?.checked || false,
                bb: document.getElementById('set-ind-bb')?.checked || false,
                rsi: document.getElementById('set-ind-rsi')?.checked || false,
                macd: document.getElementById('set-ind-macd')?.checked || false,
            },
        };
        await apiPut('/api/v1/auth/settings', payload);
        showNotification('Preferences saved successfully!', 'success');
    } catch (e) {
        showNotification('Failed to save preferences', 'error');
    }
}

function applyTheme(theme) {
    if (theme === 'light') {
        document.documentElement.style.setProperty('--bg-primary', '#ffffff');
        document.documentElement.style.setProperty('--bg-secondary', '#f5f5f5');
        document.documentElement.style.setProperty('--text-primary', '#1a1a2e');
        document.documentElement.style.setProperty('--text-secondary', '#4a4a6a');
        document.documentElement.style.setProperty('--text-muted', '#8888aa');
        document.documentElement.style.setProperty('--card-bg', '#ffffff');
        document.documentElement.style.setProperty('--border', '#e0e0e0');
        document.documentElement.style.setProperty('--border-light', '#eeeeee');
    } else if (theme === 'dark') {
        document.documentElement.style.setProperty('--bg-primary', '#0a0e17');
        document.documentElement.style.setProperty('--bg-secondary', '#111827');
        document.documentElement.style.setProperty('--text-primary', '#e2e8f0');
        document.documentElement.style.setProperty('--text-secondary', '#94a3b8');
        document.documentElement.style.setProperty('--text-muted', '#64748b');
        document.documentElement.style.setProperty('--card-bg', '#1a1f2e');
        document.documentElement.style.setProperty('--border', '#2a2f3e');
        document.documentElement.style.setProperty('--border-light', '#1e2332');
    }
    // System theme uses CSS prefers-color-scheme
    showNotification(`Theme changed to ${theme}`, 'success');
}

/* API Key Functions */
function generateApiKey() {
    showCreateApiKey();
}

async function revokeApiKey(keyId) {
    if (!confirm('Are you sure you want to revoke this API key? This action cannot be undone.')) return;
    try {
        await apiDelete(`/api/v1/auth/api-keys/${keyId}`);
        showNotification('API key revoked successfully', 'success');
        loadApiKeys();
    } catch (e) {
        showNotification('Failed to revoke API key: ' + (e.message || 'Unknown error'), 'error');
    }
}

// ============================================================
// CONTROL CENTER (System Control)
// ============================================================

async function loadControlStatus() {
    const grid = document.getElementById('control-grid');
    if (!grid) return;
    try {
        const data = await apiGet('/api/v1/control/status');

        const statusEl = document.getElementById('ctrl-system-status');
        if (statusEl) {
            statusEl.textContent = data.is_running ? 'RUNNING' : 'HALTED';
            statusEl.style.color = data.is_running ? 'var(--success)' : 'var(--danger)';
        }
        const uptimeEl = document.getElementById('ctrl-uptime');
        if (uptimeEl) uptimeEl.textContent = data.uptime || '0s';
        const stratEl = document.getElementById('ctrl-active-strategies');
        if (stratEl) stratEl.textContent = data.active_strategies != null ? data.active_strategies + ' / ' + (data.total_strategies || '?') : '—';
        const posEl = document.getElementById('ctrl-open-positions');
        if (posEl) posEl.textContent = data.n_open_positions != null ? String(data.n_open_positions) : '—';
        const startedEl = document.getElementById('ctrl-started-at');
        if (startedEl && data.started_at) startedEl.textContent = new Date(data.started_at).toLocaleString();
        else if (startedEl) startedEl.textContent = '—';

        const haltBanner = document.getElementById('ctrl-halt-banner');
        const haltReasonEl = document.getElementById('ctrl-halt-reason');
        if (haltBanner && haltReasonEl) {
            if (data.halt_reason) { haltReasonEl.textContent = data.halt_reason; haltBanner.classList.remove('hidden'); }
            else { haltBanner.classList.add('hidden'); }
        }

        // Kill Switch
        const ks = data.kill_switch || {};
        const ksBody = document.getElementById('ctrl-kill-switch-body');
        const ksDetails = document.getElementById('ctrl-kill-switch-details');
        if (ks.active) {
            if (ksBody) ksBody.innerHTML = '<div style="padding:16px;background:rgba(239,68,68,0.1);border-radius:8px;border:1px solid rgba(239,68,68,0.3);text-align:center;"><i class="fas fa-block" style="font-size:32px;color:var(--danger);margin-bottom:8px;display:block;"></i><div style="font-size:16px;font-weight:800;color:var(--danger);letter-spacing:1px;">KILL SWITCH ACTIVE</div><div style="font-size:12px;color:var(--text-muted);margin-top:4px;">All trading has been halted</div></div>';
            if (ksDetails) {
                ksDetails.classList.remove('hidden');
                document.getElementById('ctrl-ks-positions').textContent = ks.positions_unwound || 0;
                document.getElementById('ctrl-ks-value').textContent = '$' + (ks.total_value_unwound || 0).toFixed(2);
                document.getElementById('ctrl-ks-triggered-by').textContent = ks.triggered_by || ks.trigger || '—';
                document.getElementById('ctrl-ks-reason').textContent = ks.reason || ks.trigger_reason || '—';
            }
            const restartBtn = document.getElementById('ctrl-restart-btn');
            if (restartBtn) restartBtn.disabled = false;
        } else {
            if (ksBody) ksBody.innerHTML = '<button class="btn btn-danger" onclick="showKillSwitchConfirm()" id="ctrl-kill-btn" style="width:100%;"><i class="fas fa-stop"></i> TRIGGER KILL SWITCH</button>';
            if (ksDetails) ksDetails.classList.add('hidden');
            const restartBtn = document.getElementById('ctrl-restart-btn');
            if (restartBtn) restartBtn.disabled = true;
        }

        // Risk Governor
        const rg = data.risk_governor || {};
        const rgDot = document.getElementById('ctrl-rg-status-dot');
        const rgText = document.getElementById('ctrl-rg-status-text');
        if (rgDot) rgDot.style.background = rg.trading_halted ? 'var(--danger)' : 'var(--success)';
        if (rgText) { rgText.textContent = rg.trading_halted ? 'Trading Halted' : 'Trading Active'; rgText.style.color = rg.trading_halted ? 'var(--danger)' : 'var(--success)'; }
        if (document.getElementById('ctrl-rg-drawdown')) document.getElementById('ctrl-rg-drawdown').textContent = ((rg.current_drawdown || 0) * 100).toFixed(1) + '%';
        if (document.getElementById('ctrl-rg-max-dd')) document.getElementById('ctrl-rg-max-dd').textContent = ((rg.max_drawdown || 0.15) * 100).toFixed(1) + '%';
        if (document.getElementById('ctrl-rg-daily-loss')) document.getElementById('ctrl-rg-daily-loss').textContent = ((rg.daily_loss || 0) * 100).toFixed(1) + '%';
        if (document.getElementById('ctrl-rg-daily-limit')) document.getElementById('ctrl-rg-daily-limit').textContent = ((rg.daily_loss_limit || 0.05) * 100).toFixed(1) + '%';
        const rgHaltReason = document.getElementById('ctrl-rg-halt-reason');
        if (rgHaltReason) {
            if (rg.halt_reason) { rgHaltReason.textContent = 'Halt reason: ' + rg.halt_reason; rgHaltReason.classList.remove('hidden'); }
            else { rgHaltReason.classList.add('hidden'); }
        }
        const resumeBtn = document.getElementById('ctrl-resume-btn');
        if (resumeBtn) resumeBtn.disabled = !rg.trading_halted;

    } catch (err) {
        console.error('Failed to load control status:', err);
        showNotification('Failed to load system control status: ' + err.message, 'error');
    }
}

function showKillSwitchConfirm() {
    const overlay = document.createElement('div');
    overlay.className = 'modal-overlay';
    overlay.id = 'ks-confirm-overlay';
    overlay.style.display = 'flex';
    overlay.innerHTML = '<div class="modal-content" style="max-width:420px;"><div class="modal-header"><h3><i class="fas fa-exclamation-triangle" style="color:var(--danger);"></i> Confirm Kill Switch</h3></div><div class="modal-body" style="padding:16px;"><p style="color:var(--text-secondary);font-size:14px;margin-bottom:16px;">This will immediately halt all trading and begin unwinding all open positions. This action cannot be undone without a manual restart.</p><div class="form-group"><label style="font-size:12px;color:var(--text-muted);">Reason (optional)</label><input type="text" id="ks-reason-input" class="input" placeholder="e.g., Manual trigger from dashboard" style="width:100%;margin-top:4px;"></div></div><div class="modal-footer" style="display:flex;gap:8px;justify-content:flex-end;padding:12px 16px;border-top:1px solid var(--border);"><button class="btn btn-outline btn-sm" onclick="closeKillSwitchConfirm()">Cancel</button><button class="btn btn-danger btn-sm" onclick="executeKillSwitch()"><i class="fas fa-stop"></i> CONFIRM</button></div></div>';
    document.body.appendChild(overlay);
}

function closeKillSwitchConfirm() {
    const overlay = document.getElementById('ks-confirm-overlay');
    if (overlay) overlay.remove();
}

async function executeKillSwitch() {
    const reasonInput = document.getElementById('ks-reason-input');
    const reason = reasonInput ? reasonInput.value.trim() || 'Manual trigger from dashboard' : 'Manual trigger from dashboard';
    const btn = document.querySelector('#ks-confirm-overlay .btn-danger');
    if (btn) { btn.disabled = true; btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Triggering...'; }
    try {
        const result = await apiPost('/api/v1/control/kill-switch/trigger', { reason: reason, trigger_type: 'manual', authorized: true });
        closeKillSwitchConfirm();
        showNotification(result.success ? 'Kill switch triggered: ' + (result.message || '') : 'Failed: ' + (result.message || ''), result.success ? 'warning' : 'error');
        await loadControlStatus();
    } catch (err) {
        closeKillSwitchConfirm();
        showNotification('Error: ' + err.message, 'error');
        await loadControlStatus();
    }
}

function showRestartConfirm() {
    const overlay = document.createElement('div');
    overlay.className = 'modal-overlay';
    overlay.id = 'restart-confirm-overlay';
    overlay.style.display = 'flex';
    overlay.innerHTML = '<div class="modal-content" style="max-width:400px;"><div class="modal-header"><h3><i class="fas fa-exclamation-triangle" style="color:var(--warning);"></i> Restart System</h3></div><div class="modal-body" style="padding:16px;"><p style="color:var(--text-secondary);font-size:14px;">This will restart the trading system. All positions will be preserved. Continue?</p></div><div class="modal-footer" style="display:flex;gap:8px;justify-content:flex-end;padding:12px 16px;border-top:1px solid var(--border);"><button class="btn btn-outline btn-sm" onclick="closeRestartConfirm()">Cancel</button><button class="btn btn-warning btn-sm" onclick="executeRestart()"><i class="fas fa-restart"></i> RESTART</button></div></div>';
    document.body.appendChild(overlay);
}

function closeRestartConfirm() {
    const overlay = document.getElementById('restart-confirm-overlay');
    if (overlay) overlay.remove();
}

async function executeRestart() {
    const btn = document.querySelector('#restart-confirm-overlay .btn-warning');
    if (btn) { btn.disabled = true; btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Restarting...'; }
    try {
        const result = await apiPost('/api/v1/control/kill-switch/restart', { authorized: true });
        closeRestartConfirm();
        showNotification(result.success ? 'Restart initiated: ' + (result.message || '') : 'Restart failed: ' + (result.message || ''), result.success ? 'success' : 'error');
        await loadControlStatus();
    } catch (err) {
        closeRestartConfirm();
        showNotification('Error: ' + err.message, 'error');
        await loadControlStatus();
    }
}

async function handleResumeTrading() {
    const btn = document.getElementById('ctrl-resume-btn');
    if (btn) { btn.disabled = true; btn.innerHTML = '<i class="fas fa-spinner fa-spin"></i> Resuming...'; }
    try {
        const result = await apiPost('/api/v1/control/resume-trading', {});
        if (result.resumed) showNotification('Trading resumed successfully', 'success');
        else showNotification('Failed to resume trading', 'error');
        await loadControlStatus();
    } catch (err) {
        showNotification('Error: ' + err.message, 'error');
        await loadControlStatus();
    }
}

async function loadKillSwitchHistory() {
    const tbody = document.getElementById('ctrl-history-tbody');
    if (!tbody) return;
    try {
        const history = await apiGet('/api/v1/control/kill-switch/history?limit=20');
        if (!history || history.length === 0) { tbody.innerHTML = '<tr><td colspan="5" class="table-empty">No kill switch history available</td></tr>'; return; }
        tbody.innerHTML = history.map(function(entry) {
            var ts = entry.triggered_at ? new Date(entry.triggered_at).toLocaleString() : '—';
            var trigger = entry.trigger || entry.trigger_type || '—';
            var reason = entry.reason || '—';
            var positions = entry.positions_unwound != null ? entry.positions_unwound : (entry.unwind_result ? (entry.unwind_result.positions_closed || 0) : '—');
            var value = entry.total_value_unwound != null ? '$' + Number(entry.total_value_unwound).toFixed(2) : '—';
            return '<tr><td>' + ts + '</td><td>' + trigger + '</td><td>' + reason + '</td><td>' + positions + '</td><td>' + value + '</td></tr>';
        }).join('');
    } catch (err) {
        tbody.innerHTML = '<tr><td colspan="5" class="table-empty">Failed to load history</td></tr>';
    }
}

// Hook into switchTab to auto-load control data
(function() {
    var orig = window.switchTab;
    window.switchTab = function(tab) {
        if (typeof orig === 'function') orig(tab);
        if (tab === 'control') { loadControlStatus(); loadKillSwitchHistory(); }
    };
})();
