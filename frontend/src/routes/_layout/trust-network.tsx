import { useEffect, useMemo, useState } from "react"
import { createFileRoute } from "@tanstack/react-router"
import {
  ReactFlow,
  Background,
  Controls,
  useNodesState,
  useEdgesState,
  type Node,
  type Edge,
  type NodeMouseHandler,
  MarkerType,
} from "@xyflow/react"
import "@xyflow/react/dist/style.css"
import { ShieldCheck, Star, MessageSquare } from "lucide-react"
import useAuth from "@/hooks/useAuth"
import { useTrustScores } from "@/hooks/useTrustScores"
import { useInteractionsWithUser } from "@/hooks/useInteractions"
import { Card, CardContent, CardHeader, CardTitle, CardDescription } from "@/components/ui/card"
import { Badge } from "@/components/ui/badge"
import {
  Sheet,
  SheetContent,
  SheetHeader,
  SheetTitle,
  SheetDescription,
} from "@/components/ui/sheet"

export const Route = createFileRoute("/_layout/trust-network")({
  component: TrustNetworkPage,
  head: () => ({
    meta: [
      {
        title: "Trust Network - RepuLink",
      },
    ],
  }),
})

interface TrustScore {
  user_id: string
  user_email: string
  user_full_name: string | null
  positive_score: number
  negative_score: number
  trust_score: number
  rating_count: number
}

const NODE_BASE_SIZE = 56
const NODE_MAX_SIZE = 120
const GRAPH_RADIUS = 260

function trustColor(score: number): string {
  const clamped = Math.max(-1, Math.min(1, score))
  const hue = ((clamped + 1) / 2) * 120 // -1 -> red(0), 0 -> yellow(60), 1 -> green(120)
  return `hsl(${hue}, 70%, 45%)`
}

function nodeSize(ratingCount: number): number {
  const scaled = NODE_BASE_SIZE + Math.sqrt(ratingCount) * 16
  return Math.min(NODE_MAX_SIZE, Math.max(NODE_BASE_SIZE, scaled))
}

function initials(name: string | null, email: string): string {
  const source = (name || email || "?").trim()
  const parts = source.split(/\s+/)
  if (parts.length >= 2) return (parts[0][0] + parts[1][0]).toUpperCase()
  return source.slice(0, 2).toUpperCase()
}

function trustBadgeVariant(score: number): "default" | "secondary" | "destructive" {
  if (score > 0.3) return "default"
  if (score < -0.3) return "destructive"
  return "secondary"
}

function buildGraph(
  currentUserId: string,
  currentUserLabel: string,
  trustScores: TrustScore[],
): { nodes: Node[]; edges: Edge[] } {
  const centerSize = NODE_BASE_SIZE + 16

  const nodes: Node[] = [
    {
      id: currentUserId,
      position: { x: 0, y: 0 },
      data: { label: currentUserLabel, isCenter: true },
      style: {
        width: centerSize,
        height: centerSize,
        borderRadius: "50%",
        background: "var(--primary)",
        color: "var(--primary-foreground)",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        fontSize: 12,
        fontWeight: 600,
        border: "2px solid var(--primary)",
      },
    },
  ]
  const edges: Edge[] = []

  const count = trustScores.length
  trustScores.forEach((score, i) => {
    const angle = (2 * Math.PI * i) / count - Math.PI / 2
    const size = nodeSize(score.rating_count)
    const color = trustColor(score.trust_score)
    nodes.push({
      id: score.user_id,
      position: {
        x: GRAPH_RADIUS * Math.cos(angle) - size / 2,
        y: GRAPH_RADIUS * Math.sin(angle) - size / 2,
      },
      data: {
        label: initials(score.user_full_name, score.user_email),
        trustScore: score.trust_score,
        ratingCount: score.rating_count,
      },
      style: {
        width: size,
        height: size,
        borderRadius: "50%",
        background: color,
        color: "white",
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        fontSize: 13,
        fontWeight: 600,
        cursor: "pointer",
        border: "2px solid white",
        boxShadow: "0 1px 4px rgba(0,0,0,0.25)",
      },
    })
    edges.push({
      id: `e-${currentUserId}-${score.user_id}`,
      source: currentUserId,
      target: score.user_id,
      style: { stroke: color, strokeWidth: 1.5 },
      markerEnd: { type: MarkerType.ArrowClosed, color },
    })
  })

  return { nodes, edges }
}

function TrustNetworkPage(): React.JSX.Element {
  const { user } = useAuth()
  const { data: trustScores, isLoading, error } = useTrustScores(user?.id)
  const [selectedUserId, setSelectedUserId] = useState<string | null>(null)

  const scores: TrustScore[] = trustScores || []
  const selectedScore = scores.find((s) => s.user_id === selectedUserId) || null

  const { nodes: builtNodes, edges: builtEdges } = useMemo(() => {
    if (!user?.id) return { nodes: [], edges: [] }
    return buildGraph(user.id, "You", scores)
  }, [user?.id, scores])

  const [nodes, setNodes, onNodesChange] = useNodesState<Node>(builtNodes)
  const [edges, setEdges, onEdgesChange] = useEdgesState<Edge>(builtEdges)

  // Re-layout only when the set of nodes actually changes (e.g. a new user is
  // rated), so refetches of identical data don't snap back a manual drag.
  const nodeIdsSignature = builtNodes.map((n) => n.id).sort().join(",")
  useEffect(() => {
    setNodes(builtNodes)
    setEdges(builtEdges)
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [nodeIdsSignature])

  const onNodeClick: NodeMouseHandler = (_event, node) => {
    if (node.id === user?.id) return
    setSelectedUserId(node.id)
  }

  return (
    <div className="flex flex-col gap-8">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Trust Network</h1>
        <p className="text-muted-foreground mt-2">
          People you've rated, visualized by local trust score (RepuLink Eq. 2). Click a node
          for interaction history.
        </p>
      </div>

      <Card>
        <CardHeader>
          <div className="flex items-center justify-between">
            <div>
              <CardTitle className="flex items-center gap-2">
                <ShieldCheck className="h-5 w-5" />
                Network Graph
              </CardTitle>
              <CardDescription>
                {scores.length} {scores.length === 1 ? "user" : "users"} you've rated &middot;
                node color = trust score, node size = ratings exchanged
              </CardDescription>
            </div>
            <div className="flex items-center gap-3 text-xs text-muted-foreground">
              <span className="flex items-center gap-1">
                <span className="inline-block h-3 w-3 rounded-full" style={{ background: trustColor(-1) }} />
                Low trust
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block h-3 w-3 rounded-full" style={{ background: trustColor(0) }} />
                Neutral
              </span>
              <span className="flex items-center gap-1">
                <span className="inline-block h-3 w-3 rounded-full" style={{ background: trustColor(1) }} />
                High trust
              </span>
            </div>
          </div>
        </CardHeader>
        <CardContent>
          {isLoading && (
            <div className="flex items-center justify-center py-24 text-sm text-muted-foreground">
              Loading trust network...
            </div>
          )}
          {error && (
            <div className="flex items-center justify-center py-24 text-sm text-destructive">
              Error loading trust network: {error.message}
            </div>
          )}
          {!isLoading && !error && scores.length === 0 && (
            <div className="flex flex-col items-center justify-center py-24 text-center">
              <h3 className="text-lg font-semibold">No interacted users yet</h3>
              <p className="text-muted-foreground mt-1">
                Rate an accepted interaction to start building your trust network
              </p>
            </div>
          )}
          {!isLoading && !error && scores.length > 0 && (
            <div style={{ height: 560 }} className="rounded-lg border bg-muted/20">
              <ReactFlow
                nodes={nodes}
                edges={edges}
                onNodesChange={onNodesChange}
                onEdgesChange={onEdgesChange}
                onNodeClick={onNodeClick}
                fitView
                nodesDraggable
                nodesConnectable={false}
                elementsSelectable
                proOptions={{ hideAttribution: true }}
              >
                <Background />
                <Controls showInteractive={false} />
              </ReactFlow>
            </div>
          )}
        </CardContent>
      </Card>

      <Sheet open={Boolean(selectedUserId)} onOpenChange={(open) => !open && setSelectedUserId(null)}>
        <SheetContent side="right" className="w-full sm:max-w-lg overflow-y-auto">
          <SheetHeader>
            <SheetTitle>{selectedScore?.user_full_name || selectedScore?.user_email}</SheetTitle>
            <SheetDescription>{selectedScore?.user_email}</SheetDescription>
          </SheetHeader>
          {selectedScore && (
            <div className="px-4 pb-4 space-y-6">
              <div className="grid grid-cols-3 gap-3 text-center">
                <div className="rounded-lg border p-3">
                  <div className="text-xs text-muted-foreground">Trust Score</div>
                  <Badge variant={trustBadgeVariant(selectedScore.trust_score)} className="mt-1">
                    {selectedScore.trust_score.toFixed(3)}
                  </Badge>
                </div>
                <div className="rounded-lg border p-3">
                  <div className="text-xs text-muted-foreground">Positive</div>
                  <div className="font-semibold mt-1">{selectedScore.positive_score}</div>
                </div>
                <div className="rounded-lg border p-3">
                  <div className="text-xs text-muted-foreground">Negative</div>
                  <div className="font-semibold mt-1">{selectedScore.negative_score}</div>
                </div>
              </div>

              <InteractionHistory
                otherUserId={selectedScore.user_id}
                otherUserName={selectedScore.user_full_name || selectedScore.user_email}
              />
            </div>
          )}
        </SheetContent>
      </Sheet>
    </div>
  )
}

function InteractionHistory({
  otherUserId,
  otherUserName,
}: { otherUserId: string; otherUserName: string }): React.JSX.Element {
  const { user } = useAuth()
  const { data: interactions, isLoading, error } = useInteractionsWithUser(otherUserId)

  if (isLoading) {
    return <div className="text-sm text-muted-foreground">Loading interaction history...</div>
  }
  if (error) {
    return <div className="text-sm text-destructive">Failed to load interaction history</div>
  }
  if (!interactions || interactions.length === 0) {
    return <div className="text-sm text-muted-foreground">No interaction history.</div>
  }

  return (
    <div className="space-y-3">
      <h4 className="text-sm font-medium flex items-center gap-2">
        <MessageSquare className="w-4 h-4" />
        Interaction History ({interactions.length})
      </h4>
      {interactions.map((interaction: any) => (
        <div key={interaction.id} className="rounded-lg border p-3 space-y-2">
          <div className="flex items-center justify-between">
            <Badge
              variant={
                interaction.status === "accepted"
                  ? "default"
                  : interaction.status === "denied"
                    ? "destructive"
                    : "secondary"
              }
            >
              {interaction.status}
            </Badge>
            <span className="text-xs text-muted-foreground">
              {new Date(interaction.created_at).toLocaleDateString()}
            </span>
          </div>
          {interaction.message && (
            <p className="text-sm text-foreground">{interaction.message}</p>
          )}
          {interaction.ratings?.length > 0 && (
            <div className="space-y-2 border-t pt-2">
              {interaction.ratings.map((rating: any) => {
                const isFromMe = rating.rater_id === user?.id
                const from = isFromMe ? "You" : rating.rater_full_name || rating.rater_email
                const to = isFromMe ? otherUserName : "You"
                return (
                  <div key={rating.id} className="text-xs space-y-1">
                    <div className="flex items-center gap-2">
                      <Star className="w-3 h-3" />
                      <span className="font-medium">
                        {rating.rating > 0 ? `+${rating.rating}` : rating.rating}/5
                      </span>
                      <span className="text-muted-foreground">
                        From: {from} → To: {to}
                      </span>
                    </div>
                    {rating.comment && <p className="text-muted-foreground pl-5">{rating.comment}</p>}
                  </div>
                )
              })}
            </div>
          )}
        </div>
      ))}
    </div>
  )
}
