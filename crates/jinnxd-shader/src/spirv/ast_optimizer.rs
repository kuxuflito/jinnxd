//! Block and flag cleanup of the structured AST: an empty `if` is removed and
//! its `else` becomes an `if` on the inverted condition; an empty `else` or an
//! unread goto-flag assignment is removed.
use super::structured_program::*;
use std::collections::VecDeque;

impl StructuredFunction {
    pub(super) fn optimize(&mut self) -> Option<()> {
        loop {
            let empty = self.remove_empty_blocks()?;
            let assigns = self.remove_unread_flag_assigns()?;
            if !empty && !assigns {
                break;
            }
        }
        Some(())
    }

    fn remove_empty_blocks(&mut self) -> Option<bool> {
        let mut changed = false;
        let mut pending = VecDeque::from([MAIN]);
        while let Some(block) = pending.pop_front() {
            let mut child = self.first(block);
            while let Some(node) = child {
                if self.block_kind(node).is_some() {
                    pending.push_back(node);
                }
                child = self.next(node);
            }
            if self.first(block).is_some() {
                continue;
            }
            match self.block_kind(block) {
                Some(BlockKind::If) => {
                    if let Some(next) = self.next(block)
                        && self.is_block(next, BlockKind::Else)
                    {
                        let inverse = self.not(self.condition(block)?);
                        if let Kind::Block {
                            kind, condition, ..
                        } = &mut self.nodes[next].kind
                        {
                            *kind = BlockKind::If;
                            *condition = Some(inverse);
                        }
                    }
                    self.remove(block)?;
                    changed = true;
                }
                Some(BlockKind::Else) => {
                    self.remove(block)?;
                    changed = true;
                }
                _ => {}
            }
        }
        Some(changed)
    }

    fn remove_unread_flag_assigns(&mut self) -> Option<bool> {
        let mut read = vec![false; self.flags.len()];
        let mut assigns = Vec::new();
        self.walk(|event| match event {
            Event::Enter(block) => {
                if self.is_block(block, BlockKind::If) {
                    self.mark_read_flags(self.condition(block), &mut read);
                }
            }
            Event::Leave(block) => {
                if self.is_block(block, BlockKind::DoWhile) {
                    self.mark_read_flags(self.condition(block), &mut read);
                }
            }
            Event::Visit(node) => {
                if let Kind::Assign { flag, value } = self.nodes[node].kind {
                    self.mark_read_flags(Some(value), &mut read);
                    assigns.push((node, flag));
                }
            }
        });
        let mut changed = false;
        for (node, flag) in assigns {
            if !read[flag] {
                self.remove(node)?;
                changed = true;
            }
        }
        Some(changed)
    }

    fn mark_read_flags(&self, condition: Option<usize>, read: &mut [bool]) {
        let mut pending: Vec<usize> = condition.into_iter().collect();
        while let Some(expr) = pending.pop() {
            match self.exprs[expr] {
                Expr::Flag(flag) => read[flag] = true,
                Expr::Not(operand) => pending.push(operand),
                Expr::And(left, right) | Expr::Or(left, right) => {
                    pending.extend([left, right]);
                }
                Expr::Value(_) | Expr::Constant(_) => {}
            }
        }
    }
}
