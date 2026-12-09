import React, { useEffect, useRef } from 'react';
import { appConfig } from '../../config/appConfig';

const GOOGLE_SCRIPT_ID = 'google-identity-services';

export default function GoogleSignInButton({ disabled = false, onCredential, onError }) {
  const buttonContainer = useRef(null);
  const credentialHandler = useRef(onCredential);
  const errorHandler = useRef(onError);

  useEffect(() => {
    credentialHandler.current = onCredential;
    errorHandler.current = onError;
  }, [onCredential, onError]);

  useEffect(() => {
    const container = buttonContainer.current;
    if (!appConfig.googleClientId || !container) return undefined;

    let active = true;
    let script = document.getElementById(GOOGLE_SCRIPT_ID);
    const renderGoogleButton = () => {
      if (!active || !window.google?.accounts?.id) return;

      window.google.accounts.id.initialize({
        client_id: appConfig.googleClientId,
        callback: (response) => {
          if (response.credential) {
            credentialHandler.current?.(response.credential);
          } else {
            errorHandler.current?.('Google did not return an ID token. Please try again.');
          }
        },
      });
      window.google.accounts.id.renderButton(container, {
        theme: 'filled_black',
        size: 'large',
        text: 'continue_with',
        shape: 'rectangular',
        width: container.clientWidth || 320,
      });
    };
    const handleScriptError = () => {
      if (active) errorHandler.current?.('Unable to load Google sign-in. Please try again later.');
    };

    if (window.google?.accounts?.id) {
      renderGoogleButton();
    } else {
      if (!script) {
        script = document.createElement('script');
        script.id = GOOGLE_SCRIPT_ID;
        script.src = 'https://accounts.google.com/gsi/client';
        script.async = true;
        script.defer = true;
      }
      script.addEventListener('load', renderGoogleButton);
      script.addEventListener('error', handleScriptError);
      if (!script.isConnected) document.head.appendChild(script);
    }

    return () => {
      active = false;
      if (script) {
        script.removeEventListener('load', renderGoogleButton);
        script.removeEventListener('error', handleScriptError);
      }
      container.replaceChildren();
    };
  }, []);

  if (!appConfig.googleClientId) {
    return (
      <p className="text-center text-[11px] text-slate-400" role="status">
        Google sign-in needs VITE_GOOGLE_CLIENT_ID configured.
      </p>
    );
  }

  return (
    <div
      ref={buttonContainer}
      className={`flex min-h-10 justify-center ${disabled ? 'pointer-events-none opacity-60' : ''}`}
      aria-label="Continue with Google"
    />
  );
}
