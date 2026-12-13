output "ecs_cluster_arn" {
  value = aws_ecs_cluster.aegis.arn
}

output "rds_endpoint" {
  value = aws_db_instance.pgvector.endpoint
}

output "redis_endpoint" {
  value = aws_elasticache_cluster.semantic_cache.cache_nodes[0].address
}

output "opensearch_endpoint" {
  value = aws_opensearch_domain.bm25.endpoint
}
