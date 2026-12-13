variable "aws_region" {
  type    = string
  default = "us-east-1"
}

variable "project_name" {
  type    = string
  default = "aegis-ops"
}

variable "bedrock_model_id" {
  type    = string
  default = "anthropic.claude-3-5-sonnet-20241022-v2:0"
}

variable "private_subnet_ids" {
  type    = list(string)
  default = ["subnet-00000001", "subnet-00000002"]
}

variable "db_username" {
  type    = string
  default = "aegis_admin"
}
