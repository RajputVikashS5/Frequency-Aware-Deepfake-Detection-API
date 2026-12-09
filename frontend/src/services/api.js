import axios from 'axios';
import { appConfig } from '../config/appConfig';
import { authService } from './authService';

/**
 * Pre-configured Axios instance for FastAPI backend calls.
 */
export const apiClient = axios.create({
  baseURL: appConfig.apiBaseUrl,
  timeout: 45000,
  headers: {
    'Accept': 'application/json',
  },
});

apiClient.interceptors.request.use((config) => {
  const token = authService.getToken();
  if (token) {
    if (typeof config.headers?.set === 'function') {
      config.headers.set('Authorization', `Bearer ${token}`);
    } else {
      config.headers = { ...config.headers, Authorization: `Bearer ${token}` };
    }
  }
  return config;
});

apiClient.interceptors.response.use(
  (response) => response,
  (error) => {
    let message = 'An unexpected network error occurred.';
    if (error.response) {
      message = error.response.data?.detail || `Server returned error ${error.response.status}`;
    } else if (error.request) {
      message = `Cannot reach backend at ${appConfig.apiBaseUrl}. Please ensure the server is running.`;
    } else {
      message = error.message;
    }
    return Promise.reject(new Error(message));
  }
);
