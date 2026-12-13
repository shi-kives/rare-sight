import React, { createContext, useContext, useState, useEffect, useCallback } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import { getMeApi, loginApi, signupApi } from '../api/auth.js';
import { useToast } from './ToastContext.jsx';

const AuthContext = createContext(null);

export const AuthProvider = ({ children }) => {
  const [user, setUser] = useState(null);
  const [loading, setLoading] = useState(true);
  const navigate = useNavigate();
  const location = useLocation();
  const { showToast } = useToast();

  // Helper to extract first letter
  const getAvatarInitial = (name) => {
    if (!name || typeof name !== 'string') return 'U';
    return name.trim().charAt(0).toUpperCase();
  };

  // Restore only sessions that the API still recognizes.
  useEffect(() => {
    let active = true;
    const restore = async () => {
      try {
        const token = localStorage.getItem('rs_token') || sessionStorage.getItem('rs_token');
        if (!token) return;
        const data = await getMeApi();
        if (active && data.user) {
          setUser({ ...data.user, avatarInitial: getAvatarInitial(data.user.name) });
          const storedUser = JSON.stringify({ ...data.user, avatarInitial: getAvatarInitial(data.user.name) });
          if (localStorage.getItem('rs_token')) localStorage.setItem('rs_user', storedUser);
          else sessionStorage.setItem('rs_user', storedUser);
        }
      } catch (err) {
        localStorage.removeItem('rs_token'); localStorage.removeItem('rs_user');
        sessionStorage.removeItem('rs_token'); sessionStorage.removeItem('rs_user');
        if (err.response?.status !== 401 && import.meta.env.DEV) console.error('Could not restore session:', err);
      } finally {
        if (active) setLoading(false);
      }
    };
    restore();
    return () => { active = false; };
  }, []);

  // Check for expired session query param
  useEffect(() => {
    const params = new URLSearchParams(location.search);
    if (params.get('expired') === 'true') {
      showToast('Your session expired. Please sign in again.', 'error');
      params.delete('expired');
      const newSearch = params.toString() ? `?${params.toString()}` : '';
      navigate(`${location.pathname}${newSearch}`, { replace: true });
    }
  }, [location, navigate, showToast]);

  const login = async (email, password, rememberMe = false) => {
    try {
      const data = await loginApi(email, password);

      const token = data.access_token;
      if (!token || !data.user) throw new Error('Authentication API returned an invalid session.');
      const userData = data.user;

      const userObj = {
        ...userData,
        avatarInitial: getAvatarInitial(userData.name),
      };

      // Clear previous storage
      localStorage.removeItem('rs_token');
      localStorage.removeItem('rs_user');
      sessionStorage.removeItem('rs_token');
      sessionStorage.removeItem('rs_user');

      if (rememberMe) {
        localStorage.setItem('rs_token', token);
        localStorage.setItem('rs_user', JSON.stringify(userObj));
      } else {
        sessionStorage.setItem('rs_token', token);
        sessionStorage.setItem('rs_user', JSON.stringify(userObj));
      }

      setUser(userObj);
      return userObj;
    } catch (error) {
      throw error;
    }
  };

  const signup = async (name, email, password, role) => {
    try {
      const data = await signupApi(name, email, password, role);

      const token = data.access_token;
      if (!token || !data.user) throw new Error('Authentication API returned an invalid session.');
      const userData = data.user;

      const userObj = {
        ...userData,
        avatarInitial: getAvatarInitial(userData.name),
      };

      // Default to session storage on signup
      localStorage.removeItem('rs_token'); localStorage.removeItem('rs_user');
      sessionStorage.removeItem('rs_token'); sessionStorage.removeItem('rs_user');
      sessionStorage.setItem('rs_token', token);
      sessionStorage.setItem('rs_user', JSON.stringify(userObj));

      setUser(userObj);
      return userObj;
    } catch (error) {
      throw error;
    }
  };

  const logout = useCallback(() => {
    localStorage.removeItem('rs_token');
    localStorage.removeItem('rs_user');
    sessionStorage.removeItem('rs_token');
    sessionStorage.removeItem('rs_user');
    setUser(null);
    navigate('/login');
  }, [navigate]);

  return (
    <AuthContext.Provider value={{ user, loading, login, signup, logout }}>
      {children}
    </AuthContext.Provider>
  );
};

export const useAuth = () => {
  const context = useContext(AuthContext);
  if (!context) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
};

export default AuthContext;
