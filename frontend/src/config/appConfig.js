/**
 * Central application configuration for ImageForensics AI.
 */
export const appConfig = {
  appName: import.meta.env.VITE_APP_NAME || 'ImageForensics AI',
  appVersion: '1.0.0-academic',
  
  // Demo Mode flag: Defaults to true unless explicitly disabled in .env
  isDemoMode: import.meta.env.VITE_DEMO_MODE !== 'false',

  // Empty by default so the API uses the current origin in production.
  apiBaseUrl: import.meta.env.VITE_API_BASE_URL || '',
  googleClientId: import.meta.env.VITE_GOOGLE_CLIENT_ID || '',

  // Feature toggles (support both naming conventions)
  enableAuth: import.meta.env.VITE_ENABLE_AUTH !== 'false',
  authEnabled: import.meta.env.VITE_ENABLE_AUTH !== 'false',

  // File limits and validation rules
  maxFileSizeBytes: 10 * 1024 * 1024, // 10 Megabytes
  maxFileSizeMb: 10,
  allowedMimeTypes: ['image/jpeg', 'image/png', 'image/webp', 'image/bmp'],
  allowedExtensions: ['.jpg', '.jpeg', '.png', '.webp', '.bmp'],

  // Theme constants
  theme: {
    mode: 'dark',
    palette: {
      canvas: '#0b0f19',
      card: '#111827',
      primary: '#06b6d4',
      accentBlue: '#3b82f6',
      accentViolet: '#8b5cf6',
    },
  },

  // The history key is retained only for the read-only local-history notice.
  storageKeys: {
    history: 'imageforensics_local_history',
    sessionUser: 'imageforensics_demo_user',
    authToken: 'imageforensics_demo_token',
  },

  // Privacy and research disclaimers
  disclaimers: {
    demoNotice: 'DEMO DATA — NOT AN ACTUAL MODEL PREDICTION',
    privacyNotice: 'Live uploads may be retained when server retention is enabled; retained artifacts are owner-checked and use short-lived links.',
    researchNotice: 'Frequency-domain analysis provides probabilistic forensic indicators. It does not constitute legal proof of authenticity.',
    diagnosticNotice: 'DIAGNOSTIC OUTPUT — NOT A VALIDATED MODEL PREDICTION',
  },
};

if (appConfig.isDemoMode) {
  console.warn(
    '[ImageForensics AI] DEMO MODE is active. Results are not produced by the FastAPI model. ' +
      'Set VITE_DEMO_MODE=false to use the live API.'
  );
}

export const APP_CONFIG = appConfig;
