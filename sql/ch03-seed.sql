-- ch03 · 合成历史客服对话。相同样例可重复应用。
SET NAMES utf8mb4;

INSERT INTO conversations (user_id, status)
SELECT 'ch03-seed-shipping', '已结束' FROM DUAL
WHERE NOT EXISTS (SELECT 1 FROM conversations WHERE user_id = 'ch03-seed-shipping');

INSERT INTO conversations (user_id, status)
SELECT 'ch03-seed-warranty', '已结束' FROM DUAL
WHERE NOT EXISTS (SELECT 1 FROM conversations WHERE user_id = 'ch03-seed-warranty');

SET @shipping = (SELECT MIN(id) FROM conversations WHERE user_id = 'ch03-seed-shipping');
SET @warranty = (SELECT MIN(id) FROM conversations WHERE user_id = 'ch03-seed-warranty');

INSERT INTO messages (conversation_id, role, content)
SELECT @shipping, 'user', '运费怎么算' FROM DUAL
WHERE NOT EXISTS (SELECT 1 FROM messages WHERE conversation_id = @shipping AND role = 'user');

INSERT INTO messages (conversation_id, role, content)
SELECT @shipping, 'assistant', '单笔订单满 99 元包邮，未满收取 10 元运费，偏远地区另计。' FROM DUAL
WHERE NOT EXISTS (SELECT 1 FROM messages WHERE conversation_id = @shipping AND role = 'assistant');

INSERT INTO messages (conversation_id, role, content)
SELECT @warranty, 'user', '申请保修之前需要准备什么？' FROM DUAL
WHERE NOT EXISTS (SELECT 1 FROM messages WHERE conversation_id = @warranty AND role = 'user');

INSERT INTO messages (conversation_id, role, content)
SELECT @warranty, 'assistant', '申请保修前请准备订单号、商品型号及故障描述。' FROM DUAL
WHERE NOT EXISTS (SELECT 1 FROM messages WHERE conversation_id = @warranty AND role = 'assistant');
