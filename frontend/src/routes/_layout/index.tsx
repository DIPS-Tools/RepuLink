import { createFileRoute } from "@tanstack/react-router"
import {
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts"
import { ShieldCheck } from "lucide-react"

import useAuth from "@/hooks/useAuth"
import useReputationHistory from "@/hooks/useReputationHistory"
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card"

export const Route = createFileRoute("/_layout/")({
  component: Dashboard,
  head: () => ({
    meta: [
      {
        title: "Dashboard - RepuLink",
      },
    ],
  }),
})

function Dashboard() {
  const { user: currentUser } = useAuth()
  const { data: reputation, isLoading, error } = useReputationHistory()

  const chartData = (reputation?.history || []).map((point) => ({
    date: new Date(point.created_at).toLocaleDateString(undefined, {
      month: "short",
      day: "numeric",
    }),
    score: point.score,
  }))

  return (
    <div className="flex flex-col gap-8">
      <div>
        <h1 className="text-2xl truncate max-w-sm">
          Hi, {currentUser?.full_name || currentUser?.email} 👋
        </h1>
        <p className="text-muted-foreground">
          Welcome back, nice to see you again!!!
        </p>
      </div>

      <Card>
        <CardHeader>
          <CardTitle className="flex items-center gap-2">
            <ShieldCheck className="h-5 w-5" />
            Reputation
          </CardTitle>
          <CardDescription>
            RepuLink global reputation score (network-wide, integrates your interaction and
            endorsement history) -- updates after every rating or endorsement event
          </CardDescription>
        </CardHeader>
        <CardContent>
          {isLoading && (
            <div className="text-sm text-muted-foreground py-8 text-center">Loading...</div>
          )}
          {error && (
            <div className="text-sm text-destructive py-8 text-center">
              Error loading reputation: {error.message}
            </div>
          )}
          {!isLoading && !error && reputation && (
            <div className="flex flex-col gap-6">
              <div className="flex items-baseline gap-6">
                <div>
                  <div className="text-sm text-muted-foreground">Current Score</div>
                  <div className="text-3xl font-bold">{reputation.current_score.toFixed(4)}</div>
                </div>
                <div>
                  <div className="text-sm text-muted-foreground">Rank</div>
                  <div className="text-3xl font-bold">
                    {reputation.rank} <span className="text-base text-muted-foreground">/ {reputation.total_users}</span>
                  </div>
                </div>
              </div>

              {chartData.length > 1 ? (
                <div style={{ height: 220 }}>
                  <ResponsiveContainer width="100%" height="100%">
                    <LineChart data={chartData}>
                      <XAxis dataKey="date" fontSize={12} tickLine={false} />
                      <YAxis fontSize={12} tickLine={false} width={60} />
                      <Tooltip formatter={(value) => Number(value).toFixed(4)} />
                      <Line
                        type="monotone"
                        dataKey="score"
                        stroke="var(--primary)"
                        strokeWidth={2}
                        dot={false}
                      />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
              ) : (
                <p className="text-sm text-muted-foreground">
                  Not enough history yet -- your reputation trend will appear here after a few
                  interactions or endorsements.
                </p>
              )}
            </div>
          )}
        </CardContent>
      </Card>
    </div>
  )
}
