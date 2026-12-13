import client from './client.js';

export const loginApi = async (email, password) => {
  const response = await client.post('/auth/login', { email, password });
  return response.data;
};

export const signupApi = async (name, email, password, role) => {
  const response = await client.post('/auth/signup', { name, email, password, role });
  return response.data;
};

export const getMeApi = async () => {
  const response = await client.get('/auth/me');
  return response.data;
};
