import { useQuery } from "@tanstack/react-query"

const apiBase = import.meta.env.VITE_API_URL ?? ""

function authHeader() {
  const token = localStorage.getItem("access_token")
  const headers: Record<string, string> = {}
  if (token) headers.Authorization = `Bearer ${token}`
  return headers
}

export interface ReputationHistoryPoint {
  score: number
  created_at: string
}

export interface ReputationHistoryPublic {
  history: ReputationHistoryPoint[]
  current_score: number
  rank: number
  total_users: number
}

export function useReputationHistory() {
  return useQuery<ReputationHistoryPublic>({
    queryKey: ["reputation", "me", "history"],
    queryFn: async () => {
      const res = await fetch(`${apiBase}/api/v1/reputation/me/history`, {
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
  })
}

export default useReputationHistory
