# Deliberately minimal AWS provider scaffold. Add VPC, private subnets, ECS/EKS,
# RDS, ElastiCache, S3, IAM least-privilege roles, KMS and monitoring for a real deployment.
provider "aws" {
  region = var.aws_region
}
