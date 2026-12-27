import { createContext, useContext, useState, type ReactNode } from "react";

interface AuthContextValue {
  token: string;
  setToken: (token: string) => void;
  clearToken: () => void;
  isAuthenticated: boolean;
}

const AuthContext = createContext<AuthContextValue | null>(null);

/** Holds the bearer token strictly in memory — never localStorage or URLs. */
export function AuthProvider({ children }: { children: ReactNode }) {
  const [token, setTokenState] = useState<string>("");
  return (
    <AuthContext.Provider
      value={{
        token,
        setToken: (t: string) => setTokenState(t.trim()),
        clearToken: () => setTokenState(""),
        isAuthenticated: token.length > 0,
      }}
    >
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthContextValue {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth must be used inside AuthProvider");
  return ctx;
}
