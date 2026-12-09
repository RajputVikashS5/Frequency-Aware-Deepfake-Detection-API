import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { authService } from './authService';
import { appConfig } from '../config/appConfig';

describe('authService live token validation', () => {
  const initialDemoMode = appConfig.isDemoMode;

  beforeEach(() => {
    appConfig.isDemoMode = false;
    sessionStorage.clear();
  });

  afterEach(() => {
    appConfig.isDemoMode = initialDemoMode;
    authService.logout();
    vi.unstubAllGlobals();
  });

  it('stores a bearer token only after the backend accepts it', async () => {
    const fetchMock = vi.fn().mockResolvedValue({ ok: true });
    vi.stubGlobal('fetch', fetchMock);

    await authService.loginWithToken('Bearer verified-jwt');

    expect(fetchMock).toHaveBeenCalledWith(
      `${appConfig.apiBaseUrl}/api/v1/analyses?limit=1`,
      {
        headers: {
          Accept: 'application/json',
          Authorization: 'Bearer verified-jwt',
        },
      }
    );
    expect(authService.getToken()).toBe('verified-jwt');
    expect(authService.getCurrentUser()).not.toHaveProperty('token');
  });

  it('does not store a token rejected by the backend', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: false,
      status: 401,
      json: async () => ({ detail: 'Invalid token' }),
    }));

    await expect(authService.loginWithToken('invalid-jwt')).rejects.toThrow('Invalid token');
    expect(authService.getToken()).toBeNull();
  });

  it('exchanges a Google credential and stores only the API access token', async () => {
    const fetchMock = vi.fn().mockResolvedValue({
      ok: true,
      json: async () => ({
        access_token: 'api-jwt',
        token_type: 'bearer',
        user: { email: 'user@example.com', name: 'Test User' },
      }),
    });
    vi.stubGlobal('fetch', fetchMock);

    await authService.loginWithGoogle('google-id-token');

    expect(fetchMock).toHaveBeenCalledWith(
      `${appConfig.apiBaseUrl}/api/v1/auth/google`,
      {
        method: 'POST',
        headers: {
          Accept: 'application/json',
          'Content-Type': 'application/json',
        },
        body: JSON.stringify({ credential: 'google-id-token' }),
      }
    );
    expect(authService.getToken()).toBe('api-jwt');
    expect(authService.getCurrentUser()).toMatchObject({
      email: 'user@example.com',
      name: 'Test User',
    });
    expect(authService.getCurrentUser()).not.toHaveProperty('credential');
  });

  it('does not store a token when the Google exchange fails', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue({
      ok: false,
      status: 401,
      json: async () => ({ detail: 'Invalid Google credential.' }),
    }));

    await expect(authService.loginWithGoogle('invalid-google-token'))
      .rejects.toThrow('Invalid Google credential.');
    expect(authService.getToken()).toBeNull();
  });
});
