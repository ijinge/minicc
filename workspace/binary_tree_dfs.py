from __future__ import annotations


class TreeNode:
    def __init__(self, value: int, left: "TreeNode | None" = None, right: "TreeNode | None" = None):
        self.value = value
        self.left = left
        self.right = right


def preorder_dfs(root: TreeNode | None) -> list[int]:
    result: list[int] = []

    def dfs(node: TreeNode | None) -> None:
        if node is None:
            return
        result.append(node.value)
        dfs(node.left)
        dfs(node.right)

    dfs(root)
    return result


def inorder_dfs(root: TreeNode | None) -> list[int]:
    result: list[int] = []

    def dfs(node: TreeNode | None) -> None:
        if node is None:
            return
        dfs(node.left)
        result.append(node.value)
        dfs(node.right)

    dfs(root)
    return result


def postorder_dfs(root: TreeNode | None) -> list[int]:
    result: list[int] = []

    def dfs(node: TreeNode | None) -> None:
        if node is None:
            return
        dfs(node.left)
        dfs(node.right)
        result.append(node.value)

    dfs(root)
    return result


if __name__ == "__main__":
    root = TreeNode(
        1,
        left=TreeNode(2, TreeNode(4), TreeNode(5)),
        right=TreeNode(3, TreeNode(6), TreeNode(7)),
    )

    print("Preorder:", preorder_dfs(root))
    print("Inorder:", inorder_dfs(root))
    print("Postorder:", postorder_dfs(root))
