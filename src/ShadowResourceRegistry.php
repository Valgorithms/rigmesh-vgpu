<?php

declare(strict_types=1);

namespace Valgorithms\Rigmesh\Vgpu;

use InvalidArgumentException;

final class ShadowResourceRegistry
{
    /** @var array<string, array<string, ShadowResource>> sessionId => handleId => resource */
    private array $sessions = [];

    private const array ALLOWED_KINDS = ['buffer', 'image', 'pipeline', 'shader', 'compute_kernel'];

    public function allocate(string $sessionId, string $handleId, string $kind, string $initialBytes): ShadowResource
    {
        if (!in_array($kind, self::ALLOWED_KINDS, true)) {
            throw new InvalidArgumentException("Unsupported shadow resource kind: '{$kind}'.");
        }

        $res = new ShadowResource(
            handleId: $handleId,
            kind: $kind,
            bytes: strlen($initialBytes),
            sha256: hash('sha256', $initialBytes),
            dirty: true,
            data: $initialBytes,
        );

        $this->sessions[$sessionId][$handleId] = $res;

        return $res;
    }

    public function update(string $sessionId, string $handleId, string $bytes): ShadowResource
    {
        $existing = $this->sessions[$sessionId][$handleId] ?? null;
        if ($existing === null) {
            throw new InvalidArgumentException("Unknown shadow resource '{$handleId}' in session '{$sessionId}'.");
        }

        $updated = new ShadowResource(
            handleId: $existing->handleId,
            kind: $existing->kind,
            bytes: strlen($bytes),
            sha256: hash('sha256', $bytes),
            dirty: true,
            data: $bytes,
        );

        $this->sessions[$sessionId][$handleId] = $updated;

        return $updated;
    }

    public function updateRange(string $sessionId, string $handleId, int $offset, string $bytes): ShadowResource
    {
        $existing = $this->sessions[$sessionId][$handleId] ?? null;
        if ($existing === null) {
            throw new InvalidArgumentException("Unknown shadow resource '{$handleId}' in session '{$sessionId}'.");
        }

        $len = strlen($bytes);
        if ($offset < 0 || $offset + $len > $existing->bytes) {
            throw new InvalidArgumentException(
                "Range [{$offset}, " . ($offset + $len) . ") out of bounds for resource '{$handleId}' of size {$existing->bytes}."
            );
        }

        $newData = $len === 0
            ? $existing->data
            : (substr($existing->data, 0, $offset) . $bytes . substr($existing->data, $offset + $len));

        $updated = new ShadowResource(
            handleId: $existing->handleId,
            kind: $existing->kind,
            bytes: $existing->bytes,
            sha256: hash('sha256', $newData),
            dirty: true,
            data: $newData,
        );

        $this->sessions[$sessionId][$handleId] = $updated;

        return $updated;
    }

    public function release(string $sessionId, string $handleId): bool
    {
        if (!isset($this->sessions[$sessionId][$handleId])) {
            return false;
        }

        unset($this->sessions[$sessionId][$handleId]);

        return true;
    }

    /**
     * @return list<ShadowResource>
     */
    public function allForSession(string $sessionId): array
    {
        return array_values($this->sessions[$sessionId] ?? []);
    }

    public function markClean(string $sessionId): void
    {
        if (!isset($this->sessions[$sessionId])) {
            return;
        }

        foreach ($this->sessions[$sessionId] as $handleId => $res) {
            if ($res->dirty) {
                $this->sessions[$sessionId][$handleId] = new ShadowResource(
                    handleId: $res->handleId,
                    kind: $res->kind,
                    bytes: $res->bytes,
                    sha256: $res->sha256,
                    dirty: false,
                    data: $res->data,
                );
            }
        }
    }

    public function countForSession(string $sessionId): int
    {
        return count($this->sessions[$sessionId] ?? []);
    }

    public function bytesForSession(string $sessionId): int
    {
        $total = 0;
        foreach ($this->sessions[$sessionId] ?? [] as $res) {
            $total += $res->bytes;
        }

        return $total;
    }

    public function get(string $sessionId, string $handleId): ?ShadowResource
    {
        return $this->sessions[$sessionId][$handleId] ?? null;
    }
}
