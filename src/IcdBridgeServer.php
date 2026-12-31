<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu;

use React\EventLoop\Loop;
use React\EventLoop\LoopInterface;
use React\Socket\ConnectionInterface;
use React\Socket\SocketServer;
use Throwable;
use Valgorithms\Rigmesh\Protocol\Dto\VirtualGpuSessionState;
use Valgorithms\Rigmesh\Protocol\Framing\Frame;
use Valgorithms\Rigmesh\Protocol\Framing\FrameCodec;

/**
 * Authenticated loopback TCP (127.0.0.1) RM01 bridge so the native C11 Vulkan ICD proxy
 * can query pool state, open sessions, poll pending switches, and record/trigger live GPU
 * switches identically on Windows & Linux.
 */
final class IcdBridgeServer
{
    private readonly LoopInterface $loop;
    private readonly FrameCodec $codec;
    private ?SocketServer $server = null;

    /** @var array<int, ConnectionInterface> */
    private array $connections = [];

    public function __construct(
        private readonly VirtualGpuPool $pool,
        private readonly string $authToken,
        ?LoopInterface $loop = null,
        ?FrameCodec $codec = null,
    ) {
        $this->loop = $loop ?? Loop::get();
        $this->codec = $codec ?? new FrameCodec();
    }

    public function listen(string $uri = '127.0.0.1:0'): string
    {
        $server = new SocketServer($uri, [], $this->loop);
        $server->on('connection', function (ConnectionInterface $conn): void {
            $this->handleConnection($conn);
        });
        $this->server = $server;

        return (string) $server->getAddress();
    }

    public function address(): ?string
    {
        return $this->server !== null ? (string) $this->server->getAddress() : null;
    }

    public function close(): void
    {
        if ($this->server !== null) {
            $this->server->close();
            $this->server = null;
        }
        $active = $this->connections;
        $this->connections = [];
        foreach ($active as $conn) {
            $conn->close();
        }
    }

    private function handleConnection(ConnectionInterface $conn): void
    {
        $connId = spl_object_id($conn);
        $this->connections[$connId] = $conn;
        $buffer = '';
        /** @var array<string, true> $connectionSessions */
        $connectionSessions = [];

        $conn->on('data', function (string $chunk) use ($conn, &$buffer, &$connectionSessions): void {
            $buffer .= $chunk;
            try {
                $frames = $this->codec->drain($buffer);
            } catch (Throwable) {
                $conn->close();

                return;
            }

            foreach ($frames as $frame) {
                $reply = $this->handleFrame($frame);
                $op = (string) ($frame->header['op'] ?? '');
                if (($reply->header['ok'] ?? false) === true) {
                    if ($op === 'close_session') {
                        $closedSid = (string) ($frame->header['session_id'] ?? '');
                        unset($connectionSessions[$closedSid]);
                    } elseif ($op === 'open_session' && isset($reply->header['session']['session_id'])) {
                        $connectionSessions[(string) $reply->header['session']['session_id']] = true;
                    } elseif (isset($frame->header['session_id']) && (string) $frame->header['session_id'] !== '') {
                        $connectionSessions[(string) $frame->header['session_id']] = true;
                    }
                }
                $conn->write($this->codec->encode($reply));
                if ($op === 'shutdown') {
                    $conn->end();
                    $this->close();
                    break;
                }
            }
        });

        $conn->on('close', function () use ($connId, &$connectionSessions): void {
            unset($this->connections[$connId]);
            foreach (array_keys($connectionSessions) as $sid) {
                try {
                    $this->pool->closeSession($sid);
                } catch (Throwable) {
                    // Already closed explicitly or session no longer active.
                }
            }
            $connectionSessions = [];
        });
    }

    public function handleFrame(Frame $frame): Frame
    {
        $token = (string) ($frame->header['token'] ?? '');
        if ($this->authToken === '' || !hash_equals($this->authToken, $token)) {
            return new Frame(['ok' => false, 'error' => 'unauthorized']);
        }

        $op = (string) ($frame->header['op'] ?? '');
        try {
            return match ($op) {
                'pool_status' => new Frame([
                    'ok' => true,
                    'pool' => $this->pool->descriptor()->toArray(),
                ]),
                'open_session' => new Frame([
                    'ok' => true,
                    'session' => $this->getOrCreateSession(
                        sessionId: isset($frame->header['session_id']) ? (string) $frame->header['session_id'] : null,
                        applicationId: (string) ($frame->header['application_id'] ?? 'vulkan-app'),
                        antiCheatProtected: (bool) ($frame->header['anti_cheat_protected'] ?? false),
                    )->toArray(),
                ]),
                'close_session' => (function () use ($frame): Frame {
                    $sid = (string) ($frame->header['session_id'] ?? '');
                    $this->pool->closeSession($sid);

                    return new Frame([
                        'ok' => true,
                        'closed' => true,
                        'session_id' => $sid,
                    ]);
                })(),
                'allocate_resource' => (function () use ($frame): Frame {
                    $sid = (string) ($frame->header['session_id'] ?? '');
                    $handleId = (string) ($frame->header['handle_id'] ?? '');
                    $kind = (string) ($frame->header['kind'] ?? 'buffer');
                    $initialBytes = $frame->payload !== ''
                        ? $frame->payload
                        : str_repeat("\0", max(0, (int) ($frame->header['bytes'] ?? 0)));
                    $res = $this->pool->allocateResource($sid, $handleId, $kind, $initialBytes);

                    return new Frame([
                        'ok' => true,
                        'session_id' => $sid,
                        'resource' => $res->toSummary(),
                    ]);
                })(),
                'update_resource' => (function () use ($frame): Frame {
                    $sid = (string) ($frame->header['session_id'] ?? '');
                    $handleId = (string) ($frame->header['handle_id'] ?? '');
                    $res = $this->pool->updateResource($sid, $handleId, $frame->payload);

                    return new Frame([
                        'ok' => true,
                        'session_id' => $sid,
                        'resource' => $res->toSummary(),
                    ]);
                })(),
                'update_resource_range' => (function () use ($frame): Frame {
                    $sid = (string) ($frame->header['session_id'] ?? '');
                    $handleId = (string) ($frame->header['handle_id'] ?? '');
                    $offset = (int) ($frame->header['offset'] ?? 0);
                    $res = $this->pool->updateResourceRange($sid, $handleId, $offset, $frame->payload);

                    return new Frame([
                        'ok' => true,
                        'session_id' => $sid,
                        'resource' => $res->toSummary(),
                    ]);
                })(),
                'release_resource' => (function () use ($frame): Frame {
                    $sid = (string) ($frame->header['session_id'] ?? '');
                    $handleId = (string) ($frame->header['handle_id'] ?? '');

                    return new Frame([
                        'ok' => true,
                        'session_id' => $sid,
                        'released' => $this->pool->releaseResource($sid, $handleId),
                    ]);
                })(),
                'read_resource' => (function () use ($frame): Frame {
                    $sid = (string) ($frame->header['session_id'] ?? '');
                    $handleId = (string) ($frame->header['handle_id'] ?? '');
                    $res = $this->pool->shadowResource($sid, $handleId);
                    $offset = (int) ($frame->header['offset'] ?? 0);
                    $size = isset($frame->header['size']) ? (int) $frame->header['size'] : ($res->bytes - $offset);
                    if ($offset < 0 || $size < 0 || $offset + $size > $res->bytes) {
                        throw new \InvalidArgumentException(
                            "Read range [{$offset}, " . ($offset + $size) . ") out of bounds for '{$handleId}' of size {$res->bytes}."
                        );
                    }
                    $slice = $size === 0 ? '' : substr($res->data, $offset, $size);

                    return new Frame([
                        'ok' => true,
                        'session_id' => $sid,
                        'handle_id' => $handleId,
                        'offset' => $offset,
                        'size' => strlen($slice),
                    ], $slice);
                })(),
                'submit_batch' => $this->handleSubmitBatch($frame),
                'poll_switch' => (function () use ($frame): Frame {
                    $sid = (string) ($frame->header['session_id'] ?? 'icd-default');
                    $state = $this->getOrCreateSession($sid, 'vulkan-icd', false);

                    return new Frame([
                        'ok' => true,
                        'session_id' => $state->sessionId,
                        'active_backend_key' => $state->activeBackendKey,
                        'switch_count' => $state->switchCount,
                    ]);
                })(),
                'switch_backend' => new Frame([
                    'ok' => true,
                    'migration' => $this->pool->switchBackendLive(
                        sessionId: (string) ($frame->header['session_id'] ?? ''),
                        targetBackendKey: (string) ($frame->header['target_backend_key'] ?? ''),
                        reason: (string) ($frame->header['reason'] ?? 'icd_live_switch'),
                    )->toArray(),
                ]),
                'shutdown' => new Frame(['ok' => true, 'stopping' => true]),
                default => new Frame(['ok' => false, 'error' => "unknown op: {$op}"]),
            };
        } catch (Throwable $e) {
            return new Frame(['ok' => false, 'error' => $e->getMessage()]);
        }
    }

    private function handleSubmitBatch(Frame $frame): Frame
    {
        $sid = (string) ($frame->header['session_id'] ?? '');
        $queueId = (string) ($frame->header['queue_id'] ?? 'queue-0');
        $proxyApi = (string) ($frame->header['proxy_api'] ?? 'opencl');
        if (!in_array($proxyApi, ['opencl', 'cuda', 'hip', 'vulkan'], true)) {
            throw new \InvalidArgumentException("Unsupported proxy_api '{$proxyApi}'.");
        }
        $commands = $frame->header['commands'] ?? [];
        if (!is_array($commands)) {
            throw new \InvalidArgumentException('submit_batch requires commands array.');
        }

        $result = $this->pool->executeComputeBatch($sid, array_values($commands), $frame->payload);
        $replyPayload = (string) ($result['payload'] ?? '');
        unset($result['payload']);

        $result['queue_id'] = $queueId;
        $result['proxy_api'] = $proxyApi;
        $result['roundtrips'] = 1;
        $result['batch_id'] = (string) ($frame->header['batch_id'] ?? ('batch-' . bin2hex(random_bytes(4))));

        return new Frame($result, $replyPayload);
    }

    private function getOrCreateSession(?string $sessionId, string $applicationId, bool $antiCheatProtected): VirtualGpuSessionState
    {
        if ($sessionId !== null && $sessionId !== '') {
            try {
                return $this->pool->session($sessionId);
            } catch (Throwable) {
                return $this->pool->openSession($applicationId, $antiCheatProtected, $sessionId);
            }
        }

        return $this->pool->openSession($applicationId, $antiCheatProtected, null);
    }
}
