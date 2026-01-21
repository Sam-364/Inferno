"""Radix tree data structure for prefix caching.

This implements a compressed prefix tree (radix tree / patricia trie)
for efficient storage and lookup of KV cache block references.
This is the core data structure for SGLang-style RadixAttention.

Key features:
- O(n) prefix matching where n = prefix length
- Compressed edges for memory efficiency
- Reference counting for shared prefixes
- LRU metadata for eviction
"""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Tuple, Set, Iterator
import time

from inferno.utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RadixNode:
    """A node in the radix tree.

    Each node represents a compressed edge containing multiple tokens.
    Nodes store references to KV cache blocks for the token sequence
    they represent.

    Attributes:
        tokens: Tuple of token IDs this node represents.
        block_ids: Physical block IDs for cached KV values.
        children: Child nodes keyed by first token of edge.
        parent: Parent node reference.
        ref_count: Number of active references to this node.
        last_access_time: Last time this node was accessed.
        is_leaf: Whether this is a leaf node.
    """

    tokens: Tuple[int, ...] = field(default_factory=tuple)
    block_ids: List[int] = field(default_factory=list)
    children: Dict[int, "RadixNode"] = field(default_factory=dict)
    parent: Optional["RadixNode"] = None
    ref_count: int = 0
    last_access_time: float = field(default_factory=time.time)
    is_leaf: bool = False

    # Unique identifier for this node
    node_id: int = field(default=0)

    def __post_init__(self):
        self.last_access_time = time.time()

    def get_num_tokens(self) -> int:
        """Get number of tokens in this node."""
        return len(self.tokens)

    def get_num_blocks(self) -> int:
        """Get number of blocks in this node."""
        return len(self.block_ids)

    def touch(self) -> None:
        """Update last access time."""
        self.last_access_time = time.time()

    def increment_ref(self) -> None:
        """Increment reference count."""
        self.ref_count += 1
        self.touch()

    def decrement_ref(self) -> int:
        """Decrement reference count and return new count."""
        self.ref_count = max(0, self.ref_count - 1)
        return self.ref_count

    def is_evictable(self) -> bool:
        """Check if this node can be evicted."""
        return self.ref_count == 0 and not self.children

    def add_child(self, first_token: int, child: "RadixNode") -> None:
        """Add a child node."""
        self.children[first_token] = child
        child.parent = self

    def remove_child(self, first_token: int) -> Optional["RadixNode"]:
        """Remove and return a child node."""
        child = self.children.pop(first_token, None)
        if child:
            child.parent = None
        return child

    def get_all_block_ids(self) -> List[int]:
        """Get all block IDs including from ancestors."""
        block_ids = []
        node = self
        path = []

        # Traverse up to root
        while node and node.parent is not None:
            path.append(node)
            node = node.parent

        # Collect blocks from root to this node
        for n in reversed(path):
            block_ids.extend(n.block_ids)

        return block_ids

    def __hash__(self) -> int:
        return hash(self.node_id)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RadixNode):
            return False
        return self.node_id == other.node_id


class RadixTree:
    """Radix tree for prefix caching.

    Implements a compressed prefix tree where each edge can contain
    multiple tokens. This enables efficient prefix matching and
    sharing of KV cache blocks across requests.

    The tree supports:
    - Insert: Add a new token sequence with block IDs
    - Match: Find longest matching prefix
    - Delete: Remove a sequence and its blocks
    - Eviction: Remove least recently used sequences
    """

    def __init__(self, block_size: int = 16):
        """Initialize radix tree.

        Args:
            block_size: Number of tokens per block.
        """
        self.block_size = block_size
        self._next_node_id = 0

        # Index for quick node lookup by ID (must be initialized before _create_node)
        self._nodes: Dict[int, RadixNode] = {}

        # Statistics (must be initialized before _create_node)
        self.num_nodes = 0
        self.num_blocks_cached = 0

        # Root node (represents empty prefix)
        self.root = self._create_node()

    def _create_node(
        self,
        tokens: Tuple[int, ...] = (),
        block_ids: Optional[List[int]] = None,
    ) -> RadixNode:
        """Create a new node with unique ID."""
        node = RadixNode(
            tokens=tokens,
            block_ids=block_ids or [],
            node_id=self._next_node_id,
        )
        self._next_node_id += 1
        self._nodes[node.node_id] = node
        self.num_nodes += 1
        return node

    def _remove_node(self, node: RadixNode) -> None:
        """Remove a node from the tree."""
        self._nodes.pop(node.node_id, None)
        self.num_nodes -= 1
        self.num_blocks_cached -= len(node.block_ids)

    def insert(
        self,
        token_ids: List[int],
        block_ids: List[int],
    ) -> RadixNode:
        """Insert a token sequence with associated block IDs.

        Args:
            token_ids: List of token IDs to insert.
            block_ids: Physical block IDs for KV cache.

        Returns:
            Leaf node for the inserted sequence.
        """
        if not token_ids:
            return self.root

        current = self.root
        pos = 0
        tokens = tuple(token_ids)

        while pos < len(tokens):
            first_token = tokens[pos]

            if first_token not in current.children:
                # Create new child node
                remaining_tokens = tokens[pos:]
                # Calculate which blocks belong to this segment
                start_block = pos // self.block_size
                end_block = len(tokens) // self.block_size
                segment_blocks = block_ids[start_block:end_block + 1]

                new_node = self._create_node(
                    tokens=remaining_tokens,
                    block_ids=segment_blocks,
                )
                new_node.is_leaf = True
                current.add_child(first_token, new_node)
                self.num_blocks_cached += len(segment_blocks)

                logger.debug(
                    f"Inserted {len(remaining_tokens)} tokens, "
                    f"{len(segment_blocks)} blocks"
                )
                return new_node

            child = current.children[first_token]
            child_tokens = child.tokens

            # Find common prefix length
            common_len = 0
            remaining_tokens = tokens[pos:]
            while (
                common_len < len(child_tokens)
                and common_len < len(remaining_tokens)
                and child_tokens[common_len] == remaining_tokens[common_len]
            ):
                common_len += 1

            if common_len == len(child_tokens):
                # Full match, continue to child
                child.touch()
                pos += common_len
                current = child
            elif common_len < len(child_tokens):
                # Partial match, need to split
                current = self._split_node(child, common_len)
                pos += common_len
            else:
                # Input exhausted before child
                child.touch()
                return child

        # Reached end of input
        current.is_leaf = True
        return current

    def _split_node(self, node: RadixNode, split_pos: int) -> RadixNode:
        """Split a node at the given position.

        Args:
            node: Node to split.
            split_pos: Position to split at.

        Returns:
            New intermediate node.
        """
        # Create new intermediate node
        prefix_tokens = node.tokens[:split_pos]

        # Calculate blocks for prefix
        prefix_blocks = []
        if node.block_ids:
            prefix_block_count = split_pos // self.block_size
            prefix_blocks = node.block_ids[:prefix_block_count]

        intermediate = self._create_node(
            tokens=prefix_tokens,
            block_ids=prefix_blocks,
        )

        # Update parent
        parent = node.parent
        first_token = node.tokens[0]
        if parent:
            parent.children[first_token] = intermediate
            intermediate.parent = parent

        # Update original node (becomes suffix)
        node.tokens = node.tokens[split_pos:]
        if node.block_ids:
            node.block_ids = node.block_ids[len(prefix_blocks):]

        # Re-add as child of intermediate
        intermediate.add_child(node.tokens[0], node)

        self.num_blocks_cached -= len(prefix_blocks)  # Will be re-added
        return intermediate

    def match_prefix(
        self,
        token_ids: List[int],
    ) -> Tuple[List[int], int, Optional[RadixNode]]:
        """Find longest matching prefix in the tree.

        Args:
            token_ids: Token IDs to match.

        Returns:
            Tuple of (matched_block_ids, num_matched_tokens, last_node).
        """
        if not token_ids:
            return [], 0, self.root

        current = self.root
        matched_blocks: List[int] = []
        matched_tokens = 0
        tokens = tuple(token_ids)

        while matched_tokens < len(tokens):
            first_token = tokens[matched_tokens]

            if first_token not in current.children:
                break

            child = current.children[first_token]
            child_tokens = child.tokens
            remaining_tokens = tokens[matched_tokens:]

            # Check how many tokens match
            match_len = 0
            while (
                match_len < len(child_tokens)
                and match_len < len(remaining_tokens)
                and child_tokens[match_len] == remaining_tokens[match_len]
            ):
                match_len += 1

            if match_len == 0:
                break

            if match_len == len(child_tokens):
                # Full match with child
                matched_blocks.extend(child.block_ids)
                matched_tokens += match_len
                current = child
                child.touch()
            else:
                # Partial match - can only use complete blocks
                complete_blocks = match_len // self.block_size
                if complete_blocks > 0 and child.block_ids:
                    matched_blocks.extend(child.block_ids[:complete_blocks])
                    matched_tokens += complete_blocks * self.block_size
                break

        logger.debug(
            f"Prefix match: {matched_tokens}/{len(tokens)} tokens, "
            f"{len(matched_blocks)} blocks"
        )
        return matched_blocks, matched_tokens, current

    def increment_ref(self, node: RadixNode) -> None:
        """Increment reference count for a node and its ancestors."""
        current = node
        while current and current != self.root:
            current.increment_ref()
            current = current.parent

    def decrement_ref(self, node: RadixNode) -> None:
        """Decrement reference count for a node and its ancestors."""
        current = node
        while current and current != self.root:
            current.decrement_ref()
            current = current.parent

    def evict_node(self, node: RadixNode) -> List[int]:
        """Evict a node and return its block IDs.

        Args:
            node: Node to evict.

        Returns:
            List of block IDs that were freed.
        """
        if not node.is_evictable():
            return []

        freed_blocks = list(node.block_ids)

        # Remove from parent
        if node.parent:
            for token, child in list(node.parent.children.items()):
                if child == node:
                    node.parent.remove_child(token)
                    break

        self._remove_node(node)
        return freed_blocks

    def get_evictable_nodes(self) -> List[RadixNode]:
        """Get all nodes that can be evicted (ref_count=0, no children)."""
        evictable = []

        def traverse(node: RadixNode):
            if node.is_evictable() and node != self.root:
                evictable.append(node)
            for child in node.children.values():
                traverse(child)

        traverse(self.root)

        # Sort by last access time (oldest first)
        evictable.sort(key=lambda n: n.last_access_time)
        return evictable

    def get_statistics(self) -> Dict:
        """Get tree statistics."""
        total_tokens = 0
        total_blocks = 0
        max_depth = 0

        def traverse(node: RadixNode, depth: int):
            nonlocal total_tokens, total_blocks, max_depth
            total_tokens += len(node.tokens)
            total_blocks += len(node.block_ids)
            max_depth = max(max_depth, depth)

            for child in node.children.values():
                traverse(child, depth + 1)

        traverse(self.root, 0)

        return {
            "num_nodes": self.num_nodes,
            "num_blocks_cached": self.num_blocks_cached,
            "total_tokens": total_tokens,
            "total_blocks": total_blocks,
            "max_depth": max_depth,
        }

    def clear(self) -> List[int]:
        """Clear the tree and return all block IDs."""
        all_blocks = []

        def traverse(node: RadixNode):
            all_blocks.extend(node.block_ids)
            for child in node.children.values():
                traverse(child)

        traverse(self.root)

        # Reset tree
        self._next_node_id = 0
        self.root = self._create_node()
        self._nodes = {self.root.node_id: self.root}
        self.num_nodes = 1
        self.num_blocks_cached = 0

        return all_blocks

    def __len__(self) -> int:
        """Get number of nodes in tree."""
        return self.num_nodes
