import { useQuery } from "@tanstack/react-query"

const apiBase = import.meta.env.VITE_API_URL ?? ""

function authHeader() {
  const token = localStorage.getItem("access_token")
  const headers: Record<string, string> = {}
  if (token) headers.Authorization = `Bearer ${token}`
  return headers
}

export function useTrustScores(userId?: string) {
  return useQuery({
    queryKey: ["trustScores", userId],
    queryFn: async () => {
      if (!userId) return []
      const res = await fetch(`${apiBase}/api/v1/interactions/users/${userId}/trust-scores`, {
        headers: {
          ...authHeader(),
        },
      })
      if (!res.ok) {
        const err = await res.json().catch(() => ({}))
        throw new Error(err.detail || res.statusText)
      }
      return res.json()
    },
    enabled: Boolean(userId),
  })
}

export default useTrustScores
