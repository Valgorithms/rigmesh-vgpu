<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu;

use Closure;
use RuntimeException;
use Valgorithms\Rigmesh\Protocol\Framing\Frame;

/**
 * Transport-agnostic RM01 adapter that lets VirtualGpuPool dispatch shadow resource syncs
 * and compute payloads to remote LAN or Android workers via any frame sender callable.
 */
final class RemotePeerExecutor
{
    /** @var Closure(Frame): Frame */
    private readonly Closure $sender;

    private int $callCount = 0;
    private float $lastLatencyMs = 0.0;

    /**
     * @param callable(Frame): Frame $sender sends an RM01 Frame and returns the peer reply Frame
     */
    public function __construct(
        callable $sender,
        private readonly string $defaultComputeMode = 'echo',
    ) {
        $this->sender = Closure::fromCallable($sender);
    }

    public function __invoke(string $op, string $payload): string
    {
        $frame = $this->buildFrame($op, $payload);
        $startNs = hrtime(true);
        $reply = ($this->sender)($frame);
        $this->lastLatencyMs = round((hrtime(true) - $startNs) / 1_000_000.0, 4);
        $this->callCount++;

        if (($reply->header['ok'] ?? false) !== true) {
            $err = (string) ($reply->header['error'] ?? 'remote_worker_error');
            $reason = (string) ($reply->header['reason'] ?? '');
            throw new RuntimeException($reason !== '' ? "{$err}: {$reason}" : $err);
        }

        return $reply->payload;
    }

    public function callCount(): int
    {
        return $this->callCount;
    }

    public function lastLatencyMs(): float
    {
        return $this->lastLatencyMs;
    }

    private function buildFrame(string $op, string $payload): Frame
    {
        if (str_starts_with($op, 'sync_resource:')) {
            return new Frame([
                'op' => 'sync_resource',
                'handle_id' => substr($op, strlen('sync_resource:')),
            ], $payload);
        }

        if (str_starts_with($op, 'frame:')) {
            return new Frame([
                'op' => 'compute',
                'mode' => $this->defaultComputeMode,
                'frame_id' => substr($op, strlen('frame:')),
            ], $payload);
        }

        if (str_starts_with($op, 'task:')) {
            return new Frame([
                'op' => 'compute',
                'mode' => $this->defaultComputeMode,
                'task_id' => substr($op, strlen('task:')),
            ], $payload);
        }

        return new Frame([
            'op' => 'compute',
            'mode' => $this->defaultComputeMode,
            'raw_op' => $op,
        ], $payload);
    }
}
