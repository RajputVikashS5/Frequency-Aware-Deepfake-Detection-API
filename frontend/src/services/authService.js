import { appConfig } from '../config/appConfig';

/**
 * Demo authentication is local-only. Live mode verifies API bearer tokens
 * through the backend or exchanges Google ID tokens for API bearer tokens.
 */

const USER_KEY = appConfig.storageKeys.sessionUser;
const TOKEN_KEY = appConfig.storageKeys.authToken || 'imageforensics_demo_token';

function saveSession(token, user) {
  sessionStorage.setItem(USER_KEY, JSON.stringify(user));
  sessionStorage.setItem(TOKEN_KEY, token);
}

export const authService = {
  getCurrentUser() {
    try {
      const data = sessionStorage.getItem(USER_KEY);
      return data ? JSON.parse(data) : null;
    } catch {
      return null;
    }
  },

  getToken() {
    try {
      return sessionStorage.getItem(TOKEN_KEY) || null;
    } catch {
      return null;
    }
  },

  async login(email, password) {
    if (!appConfig.isDemoMode) {
      throw new Error('Live sign-in requires a bearer token from the configured identity provider.');
    }

    // Artificial prototype latency
    await new Promise((res) => setTimeout(res, 350));

    if (!email || !password) {
      throw new Error('Please provide both email and password.');
    }

    const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    if (!emailRegex.test(email)) {
      throw new Error('Please enter a valid email address.');
    }

    const mockToken = `demo-token-${Date.now().toString(36)}-${Math.random().toString(36).substring(2, 9)}`;
    const mockUser = {
      email,
      name: email.split('@')[0],
      loggedInAt: new Date().toISOString(),
    };

    saveSession(mockToken, mockUser);
    return mockUser;
  },

  async loginWithToken(value) {
    const token = String(value || '').trim().replace(/^Bearer\s+/i, '');
    if (!token) {
      throw new Error('Enter a bearer token issued by your identity provider.');
    }

    let response;
    try {
      response = await fetch(`${appConfig.apiBaseUrl}/api/v1/analyses?limit=1`, {
        headers: {
          Accept: 'application/json',
          Authorization: `Bearer ${token}`,
        },
      });
    } catch {
      throw new Error(`Cannot reach backend at ${appConfig.apiBaseUrl}.`);
    }

    if (!response.ok) {
      let detail = `Authentication failed (${response.status}).`;
      try {
        const body = await response.json();
        if (typeof body.detail === 'string') detail = body.detail;
      } catch {
        // Keep the status-based message when the server response is not JSON.
      }
      throw new Error(detail);
    }

    const user = {
      name: 'Authenticated user',
      loggedInAt: new Date().toISOString(),
    };
    saveSession(token, user);
    return user;
  },

  async loginWithGoogle(credential) {
    if (!credential) {
      throw new Error('Google did not return an ID token. Please try again.');
    }

    let response;
    try {
      response = await fetch(`${appConfig.apiBaseUrl}/api/v1/auth/google`, {
        method: 'POST',
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ credential }),
      });
    } catch {
      throw new Error(`Cannot reach backend at ${appConfig.apiBaseUrl}.`);
    }

    let body;
    try {
      body = await response.json();
    } catch {
      throw new Error('The backend returned an invalid Google sign-in response.');
    }
    if (!body || typeof body !== 'object') {
      throw new Error('The backend returned an invalid Google sign-in response.');
    }

    if (!response.ok) {
      throw new Error(
        typeof body.detail === 'string'
          ? body.detail
          : `Google sign-in failed (${response.status}).`
      );
    }

    if (typeof body.access_token !== 'string' || !body.access_token) {
      throw new Error('The backend did not return an API access token.');
    }

    const user = {
      ...(body.user && typeof body.user === 'object' ? body.user : {}),
      loggedInAt: new Date().toISOString(),
    };
    saveSession(body.access_token, user);
    return user;
  },

  async register(email, password) {
    if (!appConfig.isDemoMode) {
      throw new Error('Account registration is handled by the configured identity provider.');
    }

    await new Promise((res) => setTimeout(res, 350));

    if (!email || !password) {
      throw new Error('Please fill in all required registration fields.');
    }

    const emailRegex = /^[^\s@]+@[^\s@]+\.[^\s@]+$/;
    if (!emailRegex.test(email)) {
      throw new Error('Please enter a valid email address.');
    }

    if (password.length < 8) {
      throw new Error('Password must be at least 8 characters long.');
    }

    const mockToken = `demo-token-${Date.now().toString(36)}-${Math.random().toString(36).substring(2, 9)}`;
    const mockUser = {
      email,
      name: email.split('@')[0],
      registeredAt: new Date().toISOString(),
    };

    saveSession(mockToken, mockUser);
    return mockUser;
  },

  logout() {
    sessionStorage.removeItem(USER_KEY);
    sessionStorage.removeItem(TOKEN_KEY);
  },

  isAuthenticated() {
    return Boolean(this.getCurrentUser() && this.getToken());
  },
};
